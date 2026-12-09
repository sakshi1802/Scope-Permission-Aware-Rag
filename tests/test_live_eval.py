import json

import numpy as np
import pytest

from app.llm import GeminiEmbedder, generate


@pytest.mark.live
def test_gemini_embedding_and_generation_live_contract():
    vector = GeminiEmbedder().query("A fictional test document has a blue marker.")
    reply = generate(
        "Return a JSON object only.",
        'Return this JSON object: {"result":"ok"}',
        max_output_tokens=32,
    )

    parsed = json.loads(reply)
    assert vector.ndim == 1
    assert np.isfinite(vector).all()
    assert isinstance(parsed, dict)
