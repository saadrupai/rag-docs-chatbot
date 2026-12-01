"""Vector (semantic) search over chunk embeddings.

- ``MemoryVectorIndex``: numpy brute-force cosine search, persisted to JSON. Fine up to
  tens of thousands of chunks and needs no database.
- ``PgVectorIndex``: PostgreSQL + pgvector with an HNSW index (cosine distance). The
  production option: durable, concurrent, and filterable with plain SQL.

Both return ``Hit.score`` as cosine similarity in [-1, 1] (higher is closer).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder
from .index import Hit


class MemoryVectorIndex:
    def __init__(self, embedder: Embedder, min_cosine: float = 0.0) -> None:
        self.embedder, self.min_cosine = embedder, min_cosine
        self._chunks: list[Chunk] = []
        self._vecs = np.zeros((0, embedder.dim), dtype=np.float32)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = np.asarray(self.embedder.embed([c.text for c in chunks]), dtype=np.float32)
        with self._lock:
            self._chunks.extend(chunks)
            self._vecs = np.vstack([self._vecs, vecs])

    def remove_doc(self, doc_id: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            removed = len(self._chunks) - len(keep)
            self._chunks = [self._chunks[i] for i in keep]
            self._vecs = self._vecs[keep] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32)
            return removed

    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self._chunks})

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        with self._lock:
            if not self._chunks:
                return []
            sims = self._vecs @ q  # vectors are normalised, so dot product == cosine
            top = np.argsort(-sims)[:k]
            return [Hit(self._chunks[i], float(sims[i]), {"cosine": float(sims[i])}) for i in top]

    def is_confident(self, hits: list[Hit]) -> bool:
        return bool(hits) and hits[0].score >= self.min_cosine

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "embedder": self.embedder.name,
            "chunks": [c.__dict__ for c in self._chunks],
            "vectors": self._vecs.round(6).tolist(),
        }))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, embedder: Embedder, min_cosine: float = 0.0) -> "MemoryVectorIndex":
        """Loads cached vectors only if they were made by the same embedding model."""
        idx = cls(embedder, min_cosine)
        if path.exists():
            data = json.loads(path.read_text())
            if data.get("embedder") == embedder.name and data["chunks"]:
                idx._chunks = [Chunk(**c) for c in data["chunks"]]
                idx._vecs = np.asarray(data["vectors"], dtype=np.float32)
        return idx


class PgVectorIndex:
    """Chunks and embeddings in PostgreSQL, searched with pgvector's HNSW index.

    One table per embedding model/dimension (``table`` defaults to ``chunks_<dim>``), so
    switching models never mixes incompatible vectors.
    """

    def __init__(self, dsn: str, embedder: Embedder, table: str | None = None,
                 min_cosine: float = 0.0, ef_search: int = 40) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.embedder, self.min_cosine, self.ef_search = embedder, min_cosine, ef_search
        self.table = table or f"chunks_{embedder.dim}"
        if not self.table.replace("_", "").isalnum():
            raise ValueError("table name must be alphanumeric/underscore")
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._lock = threading.Lock()
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                id        bigserial PRIMARY KEY,
                doc_id    text    NOT NULL,
                chunk_idx int     NOT NULL,
                text      text    NOT NULL,
                embedding vector({embedder.dim}) NOT NULL,
                UNIQUE (doc_id, chunk_idx)
            )""")
        # HNSW: approximate nearest neighbour, good recall/latency without a training step.
        self._conn.execute(f"""CREATE INDEX IF NOT EXISTS {self.table}_embedding_hnsw
            ON {self.table} USING hnsw (embedding vector_cosine_ops)""")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_doc ON {self.table} (doc_id)")

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        rows = [(c.doc_id, c.index, c.text, np.asarray(v, dtype=np.float32)) for c, v in zip(chunks, vecs)]
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(f"""
                INSERT INTO {self.table} (doc_id, chunk_idx, text, embedding) VALUES (%s, %s, %s, %s)
                ON CONFLICT (doc_id, chunk_idx) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                rows)

    def remove_doc(self, doc_id: str) -> int:
        with self._lock:
            return self._conn.execute(f"DELETE FROM {self.table} WHERE doc_id = %s", (doc_id,)).rowcount

    def doc_ids(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute(f"SELECT DISTINCT doc_id FROM {self.table} ORDER BY 1")]

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        with self._lock, self._conn.transaction():
            # ef_search trades recall for speed on the HNSW graph walk; must be >= k.
            self._conn.execute(f"SET LOCAL hnsw.ef_search = {max(self.ef_search, k)}")
            rows = self._conn.execute(f"""
                SELECT doc_id, chunk_idx, text, 1 - (embedding <=> %s) AS cosine
                FROM {self.table} ORDER BY embedding <=> %s LIMIT %s""", (q, q, k)).fetchall()
        return [Hit(Chunk(d, i, t), float(s), {"cosine": float(s)}) for d, i, t, s in rows]

    def is_confident(self, hits: list[Hit]) -> bool:
        return bool(hits) and hits[0].score >= self.min_cosine

    def save(self, path: Path) -> None:  # PostgreSQL is already durable
        pass

    def drop(self) -> None:
        """Delete the table (used by tests and the eval script)."""
        with self._lock:
            self._conn.execute(f"DROP TABLE IF EXISTS {self.table}")
