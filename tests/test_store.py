import numpy as np
import pytest

from app.ingest import Chunk
from app.store import ChunkStore


class FakeEmbedder:
    def documents(self, texts):
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    def query(self, text):
        return np.array([0.0, 1.0], dtype=np.float32)


def test_search_filters_by_role_before_ranking():
    chunks = [
        Chunk("public#p1", "public", "Public", 1, "Public info", ("intern",)),
        Chunk("private#p1", "private", "Private", 1, "Finance info", ("finance",)),
    ]
    store = ChunkStore(FakeEmbedder())
    store.index(chunks)

    try:
        hits = store.search("Finance info", "intern")

        assert [hit.id for hit in hits] == ["public#p1"]
        assert store.docs_for_role("intern") == [{"id": "public", "title": "Public"}]
    finally:
        store.close()


class CountingEmbedder:
    model_name = "counting-test-model"

    def __init__(self):
        self.document_calls = []

    def documents(self, texts):
        self.document_calls.append(list(texts))
        return np.array([[float(len(text)), 1.0] for text in texts], dtype=np.float32)

    def query(self, text):
        return np.array([1.0, 0.0], dtype=np.float32)


def test_embedding_cache_reuses_unchanged_text_and_reembeds_changes(tmp_path):
    cache_path = tmp_path / "embeddings.sqlite3"
    chunk = Chunk("memo#p1", "memo", "Memo", 1, "Original text", ("intern",))

    first_embedder = CountingEmbedder()
    first_store = ChunkStore(first_embedder, cache_path=cache_path)
    first_store.index([chunk])
    first_store.close()
    assert len(first_embedder.document_calls) == 1

    cached_embedder = CountingEmbedder()
    cached_store = ChunkStore(cached_embedder, cache_path=cache_path)
    cached_store.index([chunk])
    cached_store.close()
    assert cached_embedder.document_calls == []

    changed = Chunk("memo#p1", "memo", "Memo", 1, "Changed text", ("intern",))
    changed_embedder = CountingEmbedder()
    changed_store = ChunkStore(changed_embedder, cache_path=cache_path)
    changed_store.index([changed])
    changed_store.close()
    assert len(changed_embedder.document_calls) == 1


def test_file_database_preserves_index_when_store_reopens(tmp_path):
    db_path = tmp_path / "chunks.sqlite3"
    chunk = Chunk("memo#p1", "memo", "Memo", 1, "Persistent text", ("intern",))

    initial = ChunkStore(CountingEmbedder(), db_path=str(db_path))
    initial.index([chunk])
    initial.close()
    reopened = ChunkStore(CountingEmbedder(), db_path=str(db_path))

    try:
        assert reopened.docs_for_role("intern") == [
            {"id": "memo", "title": "Memo"}
        ]
    finally:
        reopened.close()


def test_index_rejects_mismatched_vector_count():
    store = ChunkStore(CountingEmbedder())
    store.embedding_cache.documents = lambda texts, embedder: np.empty(
        (0, 2), dtype=np.float32
    )
    chunk = Chunk("memo#p1", "memo", "Memo", 1, "Text", ("intern",))

    with pytest.raises(ValueError, match="0 vectors for 1 chunks"):
        try:
            store.index([chunk])
        finally:
            store.close()
