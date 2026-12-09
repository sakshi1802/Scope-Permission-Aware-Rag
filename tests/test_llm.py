from types import SimpleNamespace

import pytest

import app.llm


class TransientFailure(Exception):
    status_code = 503


def test_embedding_and_generation_retry_transient_failures(monkeypatch):
    calls = {"embedding": 0, "generation": 0}

    class Models:
        def embed_content(self, **kwargs):
            calls["embedding"] += 1
            if calls["embedding"] == 1:
                raise TransientFailure("temporary")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0])]
            )

        def generate_content(self, **kwargs):
            calls["generation"] += 1
            if calls["generation"] == 1:
                raise TransientFailure("temporary")
            return SimpleNamespace(text='{"answer":"ok"}')

    monkeypatch.setattr(app.llm, "get_client", lambda: SimpleNamespace(models=Models()))
    monkeypatch.setattr(app.llm, "RETRY_ATTEMPTS", 2)
    monkeypatch.setattr(app.llm, "RETRY_INITIAL_DELAY", 0)
    monkeypatch.setattr(app.llm, "RETRY_MAX_DELAY", 0)

    vectors = app.llm.GeminiEmbedder().documents(["test document"])
    response = app.llm.generate("system", "prompt")

    assert vectors.shape == (1, 2)
    assert response == '{"answer":"ok"}'
    assert calls == {"embedding": 2, "generation": 2}


def test_retry_helper_does_not_retry_permanent_failure(monkeypatch):
    calls = 0

    class PermanentFailure(Exception):
        status_code = 400

    def operation():
        nonlocal calls
        calls += 1
        raise PermanentFailure("invalid request")

    monkeypatch.setattr(app.llm, "RETRY_ATTEMPTS", 3)
    monkeypatch.setattr(app.llm, "RETRY_INITIAL_DELAY", 0)
    monkeypatch.setattr(app.llm, "RETRY_MAX_DELAY", 0)

    with pytest.raises(PermanentFailure):
        app.llm._with_retries(operation)

    assert calls == 1
