"""Hybrid retrieval: BM25 (exact terms) + vector search (meaning), fused with
Reciprocal Rank Fusion (RRF), optionally reranked by a cross-encoder.

Why RRF: BM25 scores (0 to ~10) and cosine similarities (-1 to 1) are on different
scales, so adding them needs fragile normalisation. RRF ignores raw scores and only
uses ranks: score(chunk) = sum over retrievers of 1 / (k + rank). A chunk ranked well
by either retriever rises; one ranked well by both rises most.
"""

from __future__ import annotations

from .chunking import Chunk
from .index import BM25Index, Hit


class HybridRetriever:
    def __init__(self, bm25: BM25Index, vector, rrf_k: int = 60, candidates: int = 20,
                 cosine_min: float = 0.0, reranker=None) -> None:
        self.bm25, self.vector, self.reranker = bm25, vector, reranker
        self.rrf_k, self.candidates = rrf_k, candidates
        self.cosine_min = cosine_min

    def __len__(self) -> int:
        return len(self.bm25)

    def add(self, chunks: list[Chunk]) -> None:
        self.bm25.add(chunks)
        self.vector.add(chunks)

    def remove_doc(self, doc_id: str) -> int:
        self.vector.remove_doc(doc_id)
        return self.bm25.remove_doc(doc_id)

    def doc_ids(self) -> list[str]:
        return self.bm25.doc_ids()

    def search(self, query: str, k: int = 4) -> list[Hit]:
        fused: dict[tuple[str, int], Hit] = {}
        for name, hits in (("bm25", self.bm25.search(query, self.candidates)),
                           ("cosine", self.vector.search(query, self.candidates))):
            for rank, h in enumerate(hits, 1):
                key = (h.chunk.doc_id, h.chunk.index)
                hit = fused.setdefault(key, Hit(h.chunk, 0.0, {}))
                hit.score += 1.0 / (self.rrf_k + rank)
                hit.meta[name] = h.score
                hit.meta[f"{name}_rank"] = rank
        ranked = sorted(fused.values(), key=lambda h: h.score, reverse=True)
        if self.reranker is not None:
            return self.reranker.rerank(query, ranked[: self.candidates], k)
        return ranked[:k]

    def is_confident(self, hits: list[Hit]) -> bool:
        """Guardrail on semantic evidence, not the fused score: answer only if a retrieved chunk
        is close in meaning to the question. BM25 is deliberately ignored here: a keyword match
        alone ("weather in Frankfurt" vs a chunk listing the Frankfurt region) is not evidence
        that the docs answer the question. Evals showed it let off-topic questions through."""
        return any(h.meta.get("cosine", -1.0) >= self.cosine_min for h in hits)
