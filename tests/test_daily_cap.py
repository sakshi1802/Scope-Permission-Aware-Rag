from contextlib import contextmanager
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import app.llm
from app.main import create_app
from tests.conftest import (
    FakeEmbedder,
    ORIGINAL_GET_CLIENT,
    SpyGenerate,
)


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


@pytest.fixture
def capped_client(role_corpus):
    @contextmanager
    def create(limit, clock=None):
        application = create_app(
            embedder_factory=FakeEmbedder,
            answer_generator=SpyGenerate(),
            docs_dir=role_corpus,
            chunk_db_path=":memory:",
            embedding_cache_path=":memory:",
            rate_limit_per_min=1000,
            global_daily_request_cap=limit,
            utc_clock=clock,
        )
        with TestClient(application) as client:
            assert application.state.startup_complete.wait(timeout=10)
            yield client

    return create


def _login(client, email="ava@scope.dev"):
    response = client.post("/api/login", json={"email": email})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def _ask(client, headers):
    return client.post(
        "/api/ask",
        headers=headers,
        json={"question": "What does this document say?"},
    )


def test_daily_cap_allows_requests_under_cap_and_rejects_cap_plus_one(
    capped_client,
):
    with capped_client(
        2, Clock(datetime(2026, 12, 16, 12, tzinfo=timezone.utc))
    ) as client:
        intern = _login(client)
        engineer = _login(client, "noah@scope.dev")

        assert _ask(client, intern).status_code == 200
        assert _ask(client, engineer).status_code == 200
        limited = _ask(client, intern)

    assert limited.status_code == 429
    assert limited.json()["detail"] == "Demo limit reached, try again tomorrow"
    assert int(limited.headers["retry-after"]) > 0


def test_daily_cap_resets_at_utc_midnight(capped_client):
    clock = Clock(datetime(2026, 12, 16, 23, 59, 30, tzinfo=timezone.utc))
    with capped_client(1, clock) as client:
        headers = _login(client)
        assert _ask(client, headers).status_code == 200
        limited = _ask(client, headers)
        assert limited.status_code == 429

        clock.value = datetime(2026, 12, 17, 0, 0, 1, tzinfo=timezone.utc)
        next_day = _ask(client, headers)

    assert next_day.status_code == 200


def test_daily_cap_is_disabled_at_zero(capped_client):
    with capped_client(
        0, Clock(datetime(2026, 12, 16, 12, tzinfo=timezone.utc))
    ) as client:
        headers = _login(client)
        responses = [_ask(client, headers) for _ in range(3)]

    assert [response.status_code for response in responses] == [200, 200, 200]


def test_health_endpoint_returns_ok(capped_client):
    with capped_client(0) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_health_responds_while_startup_embedding_runs(role_corpus):
    import threading

    started = threading.Event()
    release = threading.Event()

    class SlowEmbedder(FakeEmbedder):
        def documents(self, texts):
            started.set()
            assert release.wait(timeout=5)
            return super().documents(texts)

    application = create_app(
        embedder_factory=SlowEmbedder,
        docs_dir=role_corpus,
        chunk_db_path=":memory:",
        embedding_cache_path=":memory:",
    )
    with TestClient(application) as client:
        assert started.wait(timeout=5)
        response = client.get("/api/health")
        release.set()
        assert application.state.startup_complete.wait(timeout=5)

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_missing_gemini_key_has_clear_startup_error(
    role_corpus, monkeypatch, caplog
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(app.llm, "_client", None)
    monkeypatch.setattr(app.llm, "get_client", ORIGINAL_GET_CLIENT)
    application = create_app(
        docs_dir=role_corpus,
        chunk_db_path=":memory:",
        embedding_cache_path=":memory:",
    )

    with TestClient(application) as client:
        response = client.get("/api/health")
        assert application.state.startup_complete.wait(timeout=5)
        headers = _login(client)
        docs_response = client.get("/api/docs", headers=headers)
        ask_response = _ask(client, headers)

    assert response.status_code == 200
    assert (
        "GEMINI_API_KEY must be set before the application can embed documents"
        in caplog.text
    )
    assert docs_response.status_code == 503
    assert ask_response.status_code == 503
