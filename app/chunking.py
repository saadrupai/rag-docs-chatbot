"""Split documents into overlapping chunks that keep paragraphs together when possible."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str


def chunk_text(doc_id: str, text: str, max_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    """Greedy paragraph packing with word overlap between neighbouring chunks.

    Overlap keeps answers that straddle a boundary retrievable from either side.
    Paragraphs longer than ``max_words`` are split on word boundaries.
    """
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    pieces: list[list[str]] = []
    for para in re.split(r"\n\s*\n", text):
        words = para.split()
        for i in range(0, len(words), max_words):
            pieces.append(words[i : i + max_words])

    chunks: list[Chunk] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(current) + len(piece) > max_words:
            chunks.append(Chunk(doc_id, len(chunks), " ".join(current)))
            current = current[-overlap_words:]
        current.extend(piece)
    if current:
        chunks.append(Chunk(doc_id, len(chunks), " ".join(current)))
    return chunks
