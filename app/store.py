import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ingest import Chunk
from app.rbac import validate_role

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    doc_title TEXT NOT NULL,
    para INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk_roles (
    chunk_id TEXT NOT NULL REFERENCES chunks(id),
    role TEXT NOT NULL,
    PRIMARY KEY (chunk_id, role)
);
"""


@dataclass(frozen=True)
class Hit:
    id: str
    doc_title: str
    para: int
    text: str
    score: float


class EmbeddingCache:
    def __init__(self, path: str | Path | None, model_name: str):
        cache_path = str(path) if path is not None else ":memory:"
        if cache_path != ":memory:":
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS embeddings (
                   cache_key TEXT PRIMARY KEY,
                   vector BLOB NOT NULL
               )"""
        )
        self.model_name = model_name

    def close(self) -> None:
        self.db.close()

    def documents(self, texts: list[str], embedder) -> np.ndarray:
        keys = [
            hashlib.sha256(f"{self.model_name}\0{text}".encode("utf-8")).hexdigest()
            for text in texts
        ]
        vectors_by_key = {}
        missing_texts = []
        missing_keys = []
        for key, text in zip(keys, texts):
            cached = self.db.execute(
                "SELECT vector FROM embeddings WHERE cache_key = ?", (key,)
            ).fetchone()
            if cached is not None:
                vectors_by_key[key] = np.frombuffer(cached[0], dtype=np.float32)
            elif key not in missing_keys:
                missing_keys.append(key)
                missing_texts.append(text)

        if missing_texts:
            generated = embedder.documents(missing_texts)
            if len(generated) != len(missing_texts):
                raise ValueError(
                    "Embedder returned a different number of vectors than requested texts"
                )
            with self.db:
                for key, vector in zip(missing_keys, generated):
                    vector = np.asarray(vector, dtype=np.float32)
                    blob = vector.tobytes()
                    self.db.execute(
                        "INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                        (key, blob),
                    )
                    vectors_by_key[key] = np.frombuffer(blob, dtype=np.float32)

        if not keys:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([vectors_by_key[key] for key in keys])


class ChunkStore:
    def __init__(
        self,
        embedder,
        db_path: str = ":memory:",
        cache_path: str | Path | None = None,
    ):
        self.embedder = embedder
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        if db_path == ":memory:":
            self.db.executescript(
                "DROP TABLE IF EXISTS chunk_roles; DROP TABLE IF EXISTS chunks;"
            )
        self.db.executescript(SCHEMA)
        self.embedding_cache = EmbeddingCache(
            cache_path,
            getattr(embedder, "model_name", type(embedder).__qualname__),
        )

    def close(self) -> None:
        self.db.close()
        self.embedding_cache.close()

    def index(self, chunks: list[Chunk]) -> None:
        texts = [
            chunk.embedding_text or f"{chunk.doc_title}\n{chunk.text}"
            for chunk in chunks
        ]
        vectors = self.embedding_cache.documents(texts, self.embedder)
        if len(vectors) != len(chunks):
            raise ValueError(
                f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
            )
        with self.db:
            for chunk, vector in zip(chunks, vectors):
                self.db.execute(
                    """INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(id) DO UPDATE SET
                           doc_id = excluded.doc_id,
                           doc_title = excluded.doc_title,
                           para = excluded.para,
                           text = excluded.text,
                           embedding = excluded.embedding""",
                    (chunk.id, chunk.doc_id, chunk.doc_title, chunk.para, chunk.text,
                     np.asarray(vector, dtype=np.float32).tobytes()),
                )
                self.db.execute("DELETE FROM chunk_roles WHERE chunk_id = ?", (chunk.id,))
                self.db.executemany(
                    "INSERT INTO chunk_roles VALUES (?, ?)",
                    [(chunk.id, role) for role in chunk.allowed_roles],
                )
            if chunks:
                placeholders = ",".join("?" for _ in chunks)
                self.db.execute(
                    f"DELETE FROM chunks WHERE id NOT IN ({placeholders})",
                    [chunk.id for chunk in chunks],
                )
            else:
                self.db.execute("DELETE FROM chunks")
            self.db.execute(
                "DELETE FROM chunk_roles WHERE chunk_id NOT IN (SELECT id FROM chunks)"
            )

    def docs_for_role(self, role: str) -> list[dict]:
        validate_role(role)
        rows = self.db.execute(
            """SELECT DISTINCT c.doc_id, c.doc_title
               FROM chunks c JOIN chunk_roles r ON r.chunk_id = c.id
               WHERE r.role = ?
               ORDER BY c.doc_title""",
            (role,),
        ).fetchall()
        return [{"id": doc_id, "title": title} for doc_id, title in rows]

    def search(self, question: str, role: str, top_k: int = 4) -> list[Hit]:
        validate_role(role)
        rows = self.db.execute(
            """SELECT c.id, c.doc_title, c.para, c.text, c.embedding
               FROM chunks c JOIN chunk_roles r ON r.chunk_id = c.id
               WHERE r.role = ?""",
            (role,),
        ).fetchall()
        if not rows:
            return []

        query = np.asarray(self.embedder.query(question), dtype=np.float32)
        matrix = np.vstack([np.frombuffer(row[4], dtype=np.float32) for row in rows])
        scores = matrix @ query
        best = np.argsort(-scores)[:top_k]
        return [
            Hit(rows[i][0], rows[i][1], rows[i][2], rows[i][3], float(scores[i]))
            for i in best
        ]