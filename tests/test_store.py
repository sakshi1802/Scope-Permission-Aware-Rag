import numpy as np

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

    hits = store.search("Finance info", "intern")

    assert [hit.id for hit in hits] == ["public#p1"]
    assert store.docs_for_role("intern") == [{"id": "public", "title": "Public"}]
