"""Text embedding providers behind one small interface.

- ``FastEmbedEmbedder``: local ONNX model (BAAI/bge-small-en-v1.5, 384 dims). Free, no API key.
- ``OpenAIEmbedder``: any OpenAI-compatible embeddings API (text-embedding-3-small, 1536 dims).
- ``HashingEmbedder``: deterministic bag-of-words hashing. No semantics; used in tests and
  as a last-resort offline fallback so the app always starts.

All vectors are L2-normalised, so cosine similarity equals the dot product.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Protocol

import httpx


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FastEmbedEmbedder:
    """Local embeddings via fastembed (ONNX Runtime, CPU). The model downloads once (~70 MB)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # optional dependency, imported lazily

        self._model = TextEmbedding(model)
        self.name = f"fastembed:{model}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [normalize(v.tolist()) for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # bge models expect a query instruction prefix; query_embed adds it.
        return normalize(next(iter(self._model.query_embed([text]))).tolist())


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = "text-embedding-3-small",
                 base_url: str = "https://api.openai.com/v1", batch_size: int = 64) -> None:
        self.api_key, self.model = api_key, model
        self.base_url, self.batch_size = base_url.rstrip("/"), batch_size
        self.name = f"openai:{model}"
        self.dim = len(self.embed_query("dimension probe"))

    def _call(self, texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{self.base_url}/embeddings",
                       headers={"Authorization": f"Bearer {self.api_key}"},
                       json={"model": self.model, "input": texts}, timeout=60)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [normalize(d["embedding"]) for d in data]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._call(texts[i : i + self.batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._call([text])[0]


class HashingEmbedder:
    """Feature-hashed bag of stemmed words. Deterministic and dependency-free, but it only
    captures word overlap, not meaning. Good for tests, not for production retrieval."""

    def __init__(self, dim: int = 256) -> None:
        self.dim, self.name = dim, f"hashing:{dim}"

    def _vec(self, text: str) -> list[float]:
        from .index import tokenize

        v = [0.0] * self.dim
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return normalize(v)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def from_env() -> Embedder:
    """EMBEDDER=fastembed (default) | openai | hashing. Falls back to hashing if fastembed
    isn't installed, so the app still starts."""
    kind = os.getenv("EMBEDDER", "fastembed").lower()
    if kind == "openai":
        return OpenAIEmbedder(os.environ["OPENAI_API_KEY"],
                              os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                              os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    if kind == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedEmbedder(os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    except ImportError:
        return HashingEmbedder()
