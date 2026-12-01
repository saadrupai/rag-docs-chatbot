"""A small, dependency-free BM25 search index with JSON persistence.

BM25 is a strong lexical baseline: no embedding cost, and it handles product
names, error codes and exact terms very well. It misses paraphrases ("money back"
vs "refund"), which is where vector search (``vector_index``) and hybrid
retrieval (``hybrid``) come in. All retrievers share the ``Retriever`` protocol.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or "
    "our so that the their there this to was we what when where which who why will with you your "
    "about any get got me my need please tell want would could should much many long".split()
)


def _stem(t: str) -> str:
    """Very light English stemmer so 'refunds'/'refunded' match 'refund'."""
    for suffix in ("ing", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3 and not t.endswith("ss"):
            return t[: -len(suffix)]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    meta: dict = field(default_factory=dict)  # e.g. per-retriever scores in hybrid search


class Retriever(Protocol):
    def add(self, chunks: list[Chunk]) -> None: ...
    def remove_doc(self, doc_id: str) -> int: ...
    def doc_ids(self) -> list[str]: ...
    def search(self, query: str, k: int = 4) -> list[Hit]: ...


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        self._tfs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        with self._lock:
            for c in chunks:
                tf = Counter(tokenize(c.text))
                self._chunks.append(c)
                self._tfs.append(tf)
                self._df.update(tf.keys())

    def remove_doc(self, doc_id: str) -> int:
        with self._lock:
            keep = [(c, tf) for c, tf in zip(self._chunks, self._tfs) if c.doc_id != doc_id]
            removed = len(self._chunks) - len(keep)
            self._chunks = [c for c, _ in keep]
            self._tfs = [tf for _, tf in keep]
            self._df = Counter()
            for tf in self._tfs:
                self._df.update(tf.keys())
            return removed

    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self._chunks})

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        terms = tokenize(query)
        with self._lock:
            n = len(self._chunks)
            if not n or not terms:
                return []
            avgdl = sum(sum(tf.values()) for tf in self._tfs) / n
            hits: list[Hit] = []
            for chunk, tf in zip(self._chunks, self._tfs):
                dl = sum(tf.values()) or 1
                score = 0.0
                for t in terms:
                    f = tf.get(t)
                    if not f:
                        continue
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
                if score > 0:
                    hits.append(Hit(chunk, score, {"bm25": score}))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(c) for c in self._chunks]))
        tmp.replace(path)  # atomic write

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        idx = cls()
        if path.exists():
            idx.add([Chunk(**c) for c in json.loads(path.read_text())])
        return idx
