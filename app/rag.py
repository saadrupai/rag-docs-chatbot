"""Retrieval-augmented answering with citations and an honest "I don't know"."""

from __future__ import annotations

from dataclasses import dataclass

from .index import BM25Index, Hit
from .llm import LLM

NO_ANSWER = "I couldn't find that in the documents. Please contact our team and they'll help you directly."

SYSTEM_PROMPT = """You are a helpful support assistant for a company.
Answer ONLY using the numbered SOURCES provided. Rules:
- If the sources don't contain the answer, reply exactly: "{no_answer}"
- Cite sources inline like [1] or [2] after the sentences they support.
- Be concise: 2-5 sentences. Never invent prices, dates, policies or contact details.
- Answer in the same language as the question.""".format(no_answer=NO_ANSWER)


@dataclass
class Answer:
    text: str
    sources: list[dict]
    grounded: bool


class RAG:
    def __init__(self, index: BM25Index, llm: LLM, k: int = 4, min_score: float = 0.2) -> None:
        self.index, self.llm, self.k, self.min_score = index, llm, k, min_score

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, k=self.k)
        # Guardrail: weak retrieval means the docs probably don't cover this. Don't let the model guess.
        if not hits or hits[0].score < self.min_score:
            return Answer(NO_ANSWER, [], grounded=False)

        user = "SOURCES:\n" + "\n\n".join(self._fmt(i, h) for i, h in enumerate(hits, 1))
        user += f"\n\nQUESTION: {question}"
        text = self.llm.complete(SYSTEM_PROMPT, user).strip()
        grounded = NO_ANSWER not in text
        sources = [
            {"n": i, "doc": h.chunk.doc_id, "chunk": h.chunk.index, "score": round(h.score, 2),
             "preview": h.chunk.text[:160]}
            for i, h in enumerate(hits, 1)
        ] if grounded else []
        return Answer(text, sources, grounded)

    @staticmethod
    def _fmt(i: int, h: Hit) -> str:
        return f"[{i}] ({h.chunk.doc_id}) {h.chunk.text}"
