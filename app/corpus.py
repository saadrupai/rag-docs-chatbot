"""The document corpus: the BM25 index (source of truth, persisted as JSON) plus an
optional vector store kept in sync with it, and the retriever chosen by config.

Config (environment):
  RETRIEVER     bm25 (default) | vector | hybrid | graph (GraphRAG on Neo4j)
  VECTOR_STORE  memory (default) | pgvector
  DATABASE_URL  postgresql://... (for pgvector)
  NEO4J_URL / NEO4J_USER / NEO4J_PASSWORD   (for graph)
  EMBEDDER      fastembed (default) | openai | hashing      (see embeddings.py)
  MIN_COSINE    guardrail threshold for vector/hybrid search (default 0.625, tuned with eval/)
  RERANK        1 to rerank hybrid candidates with a cross-encoder (default off)
"""

from __future__ import annotations

import os
from pathlib import Path

from .chunking import Chunk
from .embeddings import Embedder
from .embeddings import from_env as embedder_from_env
from .hybrid import HybridRetriever
from .index import BM25Index, Hit

MODES = ("bm25", "vector", "hybrid", "graph")
DEFAULT_MIN_COSINE = 0.625  # best balanced accuracy in eval/ with bge-small-en-v1.5


class Corpus:
    def __init__(self, data_dir: Path, mode: str = "bm25", vector_store: str = "memory",
                 dsn: str = "", embedder: Embedder | None = None,
                 min_cosine: float = DEFAULT_MIN_COSINE, bm25_min: float = 0.2,
                 rerank: bool = False, neo4j: tuple[str, str, str] | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"RETRIEVER must be one of {MODES}")
        self.data_dir, self.mode = Path(data_dir), mode
        self.bm25 = BM25Index.load(self.data_dir / "index.json")
        self.bm25_min = bm25_min
        self.vector = None
        if mode != "bm25":
            embedder = embedder or embedder_from_env()
            if mode == "graph":
                from .graph_index import Neo4jGraphIndex

                url, user, password = neo4j or ("bolt://localhost:7687", "neo4j", "")
                self.vector = Neo4jGraphIndex(url, user, password, embedder, min_cosine=min_cosine)
            elif vector_store == "pgvector":
                from .vector_index import PgVectorIndex

                self.vector = PgVectorIndex(dsn, embedder, min_cosine=min_cosine)
            else:
                from .vector_index import MemoryVectorIndex

                self.vector = MemoryVectorIndex.load(self.data_dir / "vectors.json", embedder, min_cosine)
            self._sync_vectors()
        if mode == "hybrid":
            reranker = None
            if rerank:
                from .rerank import CrossEncoderReranker

                reranker = CrossEncoderReranker()
            self.retriever = HybridRetriever(self.bm25, self.vector, cosine_min=min_cosine, reranker=reranker)
        else:
            self.retriever = self.vector if mode in ("vector", "graph") else self.bm25

    @classmethod
    def from_env(cls, data_dir: Path) -> "Corpus":
        return cls(data_dir,
                   mode=os.getenv("RETRIEVER", "bm25").lower(),
                   vector_store=os.getenv("VECTOR_STORE", "memory").lower(),
                   dsn=os.getenv("DATABASE_URL", ""),
                   min_cosine=float(os.getenv("MIN_COSINE", DEFAULT_MIN_COSINE)),
                   rerank=os.getenv("RERANK", "") in ("1", "true", "yes"),
                   neo4j=(os.getenv("NEO4J_URL", "bolt://localhost:7687"), os.getenv("NEO4J_USER", "neo4j"),
                          os.getenv("NEO4J_PASSWORD", "")))

    @property
    def description(self) -> str:
        if self.vector is None:
            return "bm25"
        rr = getattr(self.retriever, "reranker", None)
        extra = f", {rr.name}" if rr is not None else ""
        return f"{self.mode} ({type(self.vector).__name__}, {self.vector.embedder.name}{extra})"

    def _sync_vectors(self) -> None:
        """Re-embed if the vector store doesn't hold exactly the BM25 chunks (first run,
        model change, or files edited by hand)."""
        want = {(c.doc_id, c.index) for c in self.bm25.chunks()}
        if len(self.vector) == len(want) and set(self.vector.doc_ids()) == set(self.bm25.doc_ids()):
            return
        for doc in self.vector.doc_ids():
            self.vector.remove_doc(doc)
        self.vector.add(self.bm25.chunks())
        self.vector.save(self.data_dir / "vectors.json")

    # --- Retriever protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.bm25)

    def doc_ids(self) -> list[str]:
        return self.bm25.doc_ids()

    def add(self, chunks: list[Chunk]) -> None:
        self.bm25.add(chunks)
        if self.vector is not None:
            self.vector.add(chunks)

    def remove_doc(self, doc_id: str) -> int:
        if self.vector is not None:
            self.vector.remove_doc(doc_id)
        return self.bm25.remove_doc(doc_id)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        return self.retriever.search(query, k)

    def is_confident(self, hits: list[Hit]) -> bool:
        check = getattr(self.retriever, "is_confident", None)
        if check is not None:
            return check(hits)
        return bool(hits) and hits[0].score >= self.bm25_min

    def save(self) -> None:
        self.bm25.save(self.data_dir / "index.json")
        if self.vector is not None:
            self.vector.save(self.data_dir / "vectors.json")
