"""Second-stage reranking with a cross-encoder.

Embeddings score the question and each chunk separately (bi-encoder), which is fast
but coarse. A cross-encoder reads the question and the chunk together and scores how
well the chunk answers it, which is much more precise but too slow to run over the
whole corpus. So: retrieve ~20 candidates cheaply, then rerank only those.
"""

from __future__ import annotations

from .index import Hit


class CrossEncoderReranker:
    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # optional dependency

        self._model = TextCrossEncoder(model)
        self.name = f"cross-encoder:{model}"

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = list(self._model.rerank(query, [h.chunk.text for h in hits]))
        for h, s in zip(hits, scores):
            h.meta["rerank"] = float(s)
        return sorted(hits, key=lambda h: h.meta["rerank"], reverse=True)[:k]
