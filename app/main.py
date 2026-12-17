import logging
import math
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.auth import (
    DEMO_USERS,
    DemoUser,
    create_access_token,
    current_user,
    initialize_auth,
    public_user,
)
from app.ingest import load_chunks
from app.llm import GeminiEmbedder, generate
from app.rag import answer_question
from app.store import ChunkStore

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = os.getenv("DOCS_DIR", ROOT / "docs")
FRONTEND_DIST = ROOT / "frontend" / "dist"
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer from {minimum} to {maximum}") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number from {minimum} to {maximum}") from exc
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be a number from {minimum} to {maximum}")
    return value


TOP_K = _bounded_int("TOP_K", 4, 1, 20)
MIN_SCORE = _bounded_float("MIN_SCORE", 0.55, 0, 1)
MAX_QUESTION_CHARS = _bounded_int("MAX_QUESTION_CHARS", 500, 1, 2000)
RATE_LIMIT_PER_MIN = _bounded_int("RATE_LIMIT_PER_MIN", 20, 1, 10000)
GLOBAL_DAILY_REQUEST_CAP = _bounded_int(
    "GLOBAL_DAILY_REQUEST_CAP", 0, 0, 1000000
)
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").strip().lower() == "true"

_ask_requests: dict[str, deque[float]] = defaultdict(deque)
_ask_requests_lock = threading.Lock()
_daily_request_count = 0
_daily_request_date: date | None = None
_daily_request_lock = threading.Lock()


def _check_rate_limit(user: DemoUser, limit: int) -> DemoUser:
    now = time.monotonic()
    with _ask_requests_lock:
        requests = _ask_requests[user.email]
        while requests and requests[0] <= now - 60:
            requests.popleft()
        if len(requests) >= limit:
            retry_after = max(1, math.ceil(60 - (now - requests[0])))
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        requests.append(now)
    return user


def rate_limited_user(user: DemoUser = Depends(current_user)) -> DemoUser:
    return _check_rate_limit(user, RATE_LIMIT_PER_MIN)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _check_daily_request_cap(limit: int, now: datetime | None = None) -> None:
    if limit == 0:
        return

    global _daily_request_count
    global _daily_request_date

    current_time = (now or _utc_now()).astimezone(timezone.utc)
    current_date = current_time.date()
    with _daily_request_lock:
        if _daily_request_date != current_date:
            _daily_request_date = current_date
            _daily_request_count = 0
        if _daily_request_count >= limit:
            tomorrow = current_time.replace(
                hour=0, minute=0, second=0, microsecond=0
            ) + timedelta(days=1)
            retry_after = max(
                1, math.ceil((tomorrow - current_time).total_seconds())
            )
            raise HTTPException(
                status_code=429,
                detail="Demo limit reached, try again tomorrow",
                headers={"Retry-After": str(retry_after)},
            )
        _daily_request_count += 1


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value


class LoginRequest(BaseModel):
    email: str


def create_app(
    embedder_factory=GeminiEmbedder,
    answer_generator=generate,
    docs_dir=DOCS_DIR,
    enable_docs=ENABLE_DOCS,
    chunk_db_path: str | Path | None = None,
    embedding_cache_path: str | Path | None = None,
    rate_limit_per_min: int | None = None,
    global_daily_request_cap: int | None = None,
    utc_clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """Create the API app; dependencies can be substituted for deterministic tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        initialize_auth()
        application.state.store = None
        application.state.startup_complete = threading.Event()

        def initialize_store() -> None:
            store = None
            try:
                store = ChunkStore(
                    embedder_factory(),
                    db_path=chunk_db_path or os.getenv("CHUNK_DB_PATH", ":memory:"),
                    cache_path=embedding_cache_path
                    or os.getenv(
                        "EMBEDDING_CACHE_PATH",
                        str(ROOT / ".cache" / "embeddings.sqlite3"),
                    ),
                )
                store.index(load_chunks(docs_dir))
                application.state.store = store
            except Exception as exc:
                if store is not None:
                    store.close()
                if isinstance(exc, RuntimeError) and str(exc).startswith(
                    "GEMINI_API_KEY"
                ):
                    logger.error("Document embedding failed during startup: %s", exc)
                else:
                    logger.error(
                        "Document embedding failed during startup (%s)",
                        type(exc).__name__,
                    )
            finally:
                application.state.startup_complete.set()

        startup_thread = threading.Thread(
            target=initialize_store,
            name="document-embedding-startup",
            daemon=True,
        )
        startup_thread.start()
        try:
            yield
        finally:
            startup_thread.join()
            store = application.state.store
            if store is not None:
                store.close()

    application = FastAPI(
        title="Scope",
        lifespan=lifespan,
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
    )

    if rate_limit_per_min is None:
        ask_user_dependency = rate_limited_user
    else:
        def ask_user_dependency(user: DemoUser = Depends(current_user)) -> DemoUser:
            return _check_rate_limit(user, rate_limit_per_min)

    daily_cap = (
        GLOBAL_DAILY_REQUEST_CAP
        if global_daily_request_cap is None
        else global_daily_request_cap
    )
    daily_clock = utc_clock or _utc_now

    def daily_capped_user(
        user: DemoUser = Depends(ask_user_dependency),
    ) -> DemoUser:
        _check_daily_request_cap(daily_cap, daily_clock())
        return user

    @application.get("/api/health")
    def health():
        return {"ok": True}

    @application.get("/api/roles")
    def roles():
        # Demo-only user picker; this endpoint does not authenticate callers.
        return [
            {"name": user.name, "email": user.email, "role_label": user.role_label}
            for user in DEMO_USERS.values()
        ]

    @application.get("/api/docs")
    def docs(user: DemoUser = Depends(current_user)):
        store = application.state.store
        if store is None:
            raise HTTPException(
                status_code=503,
                detail="Document index is not ready; check startup logs.",
            )
        return store.docs_for_role(user.role)

    @application.post("/api/ask")
    def ask(body: AskRequest, user: DemoUser = Depends(daily_capped_user)):
        store = application.state.store
        if store is None:
            raise HTTPException(
                status_code=503,
                detail="Document index is not ready; check startup logs.",
            )
        try:
            return answer_question(
                body.question,
                user.role,
                store,
                answer_generator,
                top_k=TOP_K,
                min_score=MIN_SCORE,
            )
        except Exception:
            logger.warning(
                "Question answering failed for user %s",
                user.email,
                exc_info=False,
            )
            raise HTTPException(
                503, "The model is unavailable right now. Please try again."
            )

    @application.post("/api/login")
    def login(body: LoginRequest):
        user = DEMO_USERS.get(body.email.strip().lower())
        if user is None:
            raise HTTPException(status_code=401, detail="Unknown demo user")
        return {"token": create_access_token(user), "user": public_user(user)}

    @application.get("/api/me")
    def me(user: DemoUser = Depends(current_user)):
        return public_user(user)

    if FRONTEND_DIST.exists():
        application.mount(
            "/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend"
        )
    return application


app = create_app()
