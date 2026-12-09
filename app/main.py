import logging
import math
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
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
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").strip().lower() == "true"


_ask_requests: dict[str, deque[float]] = defaultdict(deque)
_ask_requests_lock = threading.Lock()


def rate_limited_user(user: DemoUser = Depends(current_user)) -> DemoUser:
    now = time.monotonic()
    with _ask_requests_lock:
        requests = _ask_requests[user.email]
        while requests and requests[0] <= now - 60:
            requests.popleft()
        if len(requests) >= RATE_LIMIT_PER_MIN:
            retry_after = max(1, math.ceil(60 - (now - requests[0])))
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        requests.append(now)
    return user


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_auth()
    store = ChunkStore(
        GeminiEmbedder(),
        db_path=os.getenv("CHUNK_DB_PATH", ":memory:"),
        cache_path=os.getenv(
            "EMBEDDING_CACHE_PATH", str(ROOT / ".cache" / "embeddings.sqlite3")
        ),
    )
    store.index(load_chunks(DOCS_DIR))
    app.state.store = store
    yield


app = FastAPI(
    title="Scope",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value


class LoginRequest(BaseModel):
    email: str


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/roles")
def roles():
    # Demo-only user picker; this endpoint does not authenticate callers.
    return [
        {"name": user.name, "email": user.email, "role_label": user.role_label}
        for user in DEMO_USERS.values()
    ]


@app.get("/api/docs")
def docs(user: DemoUser = Depends(current_user)):
    return app.state.store.docs_for_role(user.role)


@app.post("/api/ask")
def ask(body: AskRequest, user: DemoUser = Depends(rate_limited_user)):
    try:
        return answer_question(
            body.question, user.role, app.state.store, generate,
            top_k=TOP_K, min_score=MIN_SCORE,
        )
    except Exception:
        logger.exception("Question answering failed for user %s", user.email)
        raise HTTPException(503, "The model is unavailable right now. Please try again.")


@app.post("/api/login")
def login(body: LoginRequest):
    user = DEMO_USERS.get(body.email.strip().lower())
    if user is None:
        raise HTTPException(status_code=401, detail="Unknown demo user")
    return {"token": create_access_token(user), "user": public_user(user)}


@app.get("/api/me")
def me(user: DemoUser = Depends(current_user)):
    return public_user(user)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")