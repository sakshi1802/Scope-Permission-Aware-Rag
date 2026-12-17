import math
import os
import time
from collections.abc import Callable
from typing import TypeVar

import numpy as np

GEN_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBEDDING_MODEL_NAME = EMBED_MODEL
REQUEST_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "30000"))
RETRY_ATTEMPTS = int(os.getenv("GEMINI_RETRY_ATTEMPTS", "3"))
RETRY_INITIAL_DELAY = float(os.getenv("GEMINI_RETRY_INITIAL_DELAY", "0.5"))
RETRY_MAX_DELAY = float(os.getenv("GEMINI_RETRY_MAX_DELAY", "4"))

_client = None
T = TypeVar("T")


def _validate_retry_settings() -> None:
    if REQUEST_TIMEOUT_MS < 1:
        raise RuntimeError("GEMINI_TIMEOUT_MS must be a positive integer")
    if RETRY_ATTEMPTS < 1:
        raise RuntimeError("GEMINI_RETRY_ATTEMPTS must be a positive integer")
    if (
        not math.isfinite(RETRY_INITIAL_DELAY)
        or not math.isfinite(RETRY_MAX_DELAY)
        or RETRY_INITIAL_DELAY < 0
        or RETRY_MAX_DELAY < 0
    ):
        raise RuntimeError("Gemini retry delays must not be negative")


_validate_retry_settings()


def _retryable(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    candidates = (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(response, "status_code", None),
    )
    for candidate in candidates:
        try:
            status = int(candidate)
        except (TypeError, ValueError):
            continue
        return status in (408, 429) or 500 <= status <= 599

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    exception_name = type(exc).__name__.lower()
    return any(
        marker in exception_name
        for marker in (
            "timeout",
            "connectionreset",
            "connecterror",
            "networkerror",
            "ratelimit",
            "toomanyrequests",
        )
    )


def _with_retries(operation: Callable[[], T]) -> T:
    delay = RETRY_INITIAL_DELAY
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return operation()
        except Exception as exc:
            if attempt + 1 == RETRY_ATTEMPTS or not _retryable(exc):
                raise
            time.sleep(min(delay, RETRY_MAX_DELAY))
            delay = min(delay * 2, RETRY_MAX_DELAY)
    raise RuntimeError("Gemini retry loop ended unexpectedly")


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY must be set before the application can embed documents"
            )

        from google import genai
        from google.genai import types

        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _client


class GeminiEmbedder:
    batch_size = 100
    model_name = EMBEDDING_MODEL_NAME

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        rows = []
        for i in range(0, len(texts), self.batch_size):
            result = _with_retries(
                lambda batch=texts[i : i + self.batch_size]: get_client().models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
            )
            rows.extend(e.values for e in result.embeddings)
        vectors = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def generate(system: str, prompt: str, max_output_tokens: int = 600) -> str:
    from google.genai import types

    response = _with_retries(
        lambda: get_client().models.generate_content(
            model=GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json",
            ),
        )
    )
    return response.text or ""