import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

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
from app.rbac import ROLES
from app.store import ChunkStore

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = os.getenv("DOCS_DIR", ROOT / "docs")
FRONTEND_DIST = ROOT / "frontend" / "dist"
TOP_K = int(os.getenv("TOP_K", 4))
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.55))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", 500))


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_auth()
    store = ChunkStore(GeminiEmbedder())
    store.index(load_chunks(DOCS_DIR))
    app.state.store = store
    yield


app = FastAPI(title="Scope", lifespan=lifespan)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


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
def ask(body: AskRequest, user: DemoUser = Depends(current_user)):
    try:
        return answer_question(
            body.question.strip(), user.role, app.state.store, generate,
            top_k=TOP_K, min_score=MIN_SCORE,
        )
    except Exception:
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