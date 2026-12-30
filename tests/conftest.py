import hashlib
import json
import os
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.llm
import app.main
from app.auth import DEMO_USERS, initialize_auth
from app.main import create_app

ORIGINAL_GET_CLIENT = app.llm.get_client


ROLE_FACTS = {
    "intern": "copper comet",
    "engineer": "silver satellite",
    "eng_manager": "violet orbit",
    "finance": "amber ledger",
    "hr": "crimson garden",
}

SYNTHETIC_CORPUS = {
    role: {
        "id": role,
        "title": f"Synthetic {role} memo",
        "text": f"The {role} reference marker is {fact}.",
        "canary": fact,
        "allowed_roles": [role],
    }
    for role, fact in ROLE_FACTS.items()
}


class FakeEmbedder:
    model_name = "test-token-hash-v1"
    dimensions = 256

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(text) for text in texts])

    def query(self, text: str) -> np.ndarray:
        return self._embed(text)


class SpyGenerate:
    def __init__(self):
        self.calls = []

    def __call__(
        self, system: str, prompt: str, max_output_tokens: int = 600
    ) -> str:
        self.calls.append((system, prompt, max_output_tokens))
        if max_output_tokens == 32:
            return json.dumps({"supported": True})
        match = re.search(r'<context id="([^"]+)"[^>]*>', prompt)
        citations = [match.group(1)] if match else []
        return json.dumps(
            {
                "answer": "The synthetic record confirms the requested detail.",
                "citations": citations,
            }
        )


@pytest.fixture(autouse=True)
def isolate_auth_and_disable_network(monkeypatch, request):
    monkeypatch.setenv("JWT_SECRET", "test-only-signing-secret-1234567890")
    if request.node.get_closest_marker("live") is not None:
        if os.getenv("RUN_LIVE_EVAL", "").lower() != "true":
            pytest.skip("set RUN_LIVE_EVAL=true to enable live Gemini evaluation")
        if not os.getenv("GEMINI_API_KEY"):
            pytest.skip("GEMINI_API_KEY is required for live Gemini evaluation")
    else:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setattr(
            app.llm,
            "get_client",
            lambda: (_ for _ in ()).throw(AssertionError("network call in test")),
        )
    initialize_auth()
    with app.main._ask_requests_lock:
        app.main._ask_requests.clear()
    with app.main._daily_request_lock:
        app.main._daily_request_count = 0
        app.main._daily_request_date = None


@pytest.fixture
def role_corpus(tmp_path):
    docs_dir = tmp_path / "synthetic-docs"
    docs_dir.mkdir()
    for role, document in SYNTHETIC_CORPUS.items():
        (docs_dir / f"{role}.md").write_text(
            f"""---
title: {document["title"]}
allowed_roles:
{chr(10).join(f"  - {allowed_role}" for allowed_role in document["allowed_roles"])}
---
# Synthetic details
{document["text"]}
""",
            encoding="utf-8",
        )
    return docs_dir


@pytest.fixture
def api_client(role_corpus):
    generator = SpyGenerate()
    application = create_app(
        embedder_factory=FakeEmbedder,
        answer_generator=generator,
        docs_dir=role_corpus,
        chunk_db_path=":memory:",
        embedding_cache_path=":memory:",
        rate_limit_per_min=1000,
    )
    with TestClient(application) as client:
        assert application.state.startup_complete.wait(timeout=10)
        client.generator = generator
        yield client


@pytest.fixture
def rate_limited_client(role_corpus):
    application = create_app(
        embedder_factory=FakeEmbedder,
        answer_generator=SpyGenerate(),
        docs_dir=role_corpus,
        chunk_db_path=":memory:",
        embedding_cache_path=":memory:",
        rate_limit_per_min=1,
    )
    with TestClient(application) as client:
        assert application.state.startup_complete.wait(timeout=10)
        yield client


@pytest.fixture
def login():
    def _login(client, email="ava@scope.dev"):
        response = client.post("/api/login", json={"email": email})
        assert response.status_code == 200
        return response.json()

    return _login


@pytest.fixture
def role_facts():
    return ROLE_FACTS.copy()


@pytest.fixture
def demo_users():
    return DEMO_USERS.copy()
