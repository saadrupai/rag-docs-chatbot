"""LLM providers behind one small interface: Anthropic Claude, any OpenAI-compatible
API, or an offline extractive fallback so the demo runs with no API key."""

from __future__ import annotations

import os
from typing import Protocol

import httpx


class LLM(Protocol):
    name: str
    # Token counts from the most recent call: {"input": int, "output": int}. Used by eval/
    # to report cost per query. Providers without usage data leave it empty.
    last_usage: dict

    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key, self.model = api_key, model
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": 800, "system": system,
                  "messages": [{"role": "user", "content": user}]},
            timeout=60,
        )
        r.raise_for_status()
        body = r.json()
        u = body.get("usage", {})
        self.last_usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)}
        return "".join(b.get("text", "") for b in body["content"] if b.get("type") == "text")


class OpenAICompatLLM:
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str) -> None:
        self.api_key, self.model, self.base_url = api_key, model, base_url.rstrip("/")
        self.last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "temperature": 0.2,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=60,
        )
        r.raise_for_status()
        body = r.json()
        u = body.get("usage", {})
        self.last_usage = {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)}
        return body["choices"][0]["message"]["content"]


class ExtractiveLLM:
    """No-API fallback: picks the sentences that best match the question across all
    retrieved sources and returns them with citations. Runs fully offline."""

    name = "extractive"
    last_usage: dict = {}

    def complete(self, system: str, user: str) -> str:
        import math
        import re

        from .index import tokenize

        body, _, question = user.partition("QUESTION:")
        q_terms = set(tokenize(question))
        sources = re.findall(r"\[(\d+)\] \([^)]*\) (.*?)(?=\n\n\[\d+\] |\Z)", body.split("SOURCES:", 1)[-1], re.S)

        sentences: list[tuple[str, str]] = []  # (source number, sentence)
        for n, text in sources:
            text = re.sub(r"#+\s*[^.]*?(?=[A-Z][a-z]+ [a-z])", "", text)  # drop markdown headings
            for s in re.split(r"(?<=[.!?])\s+", text):
                if len(s.split()) >= 4:
                    sentences.append((n, s.strip()))
        if not sentences or not q_terms:
            return ""

        # Rarer question terms count more (IDF over sentences).
        df = {t: sum(1 for _, s in sentences if t in tokenize(s)) for t in q_terms}
        def score(s: str) -> float:
            toks = set(tokenize(s))
            return sum(math.log(1 + len(sentences) / df[t]) for t in q_terms if t in toks and df[t])

        ranked = sorted(sentences, key=lambda ns: score(ns[1]), reverse=True)
        best = [ns for ns in ranked[:2] if score(ns[1]) > 0]
        return " ".join(f"{s} [{n}]" for n, s in best)


def from_env() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "").lower()
    model = os.getenv("LLM_MODEL", "")
    if provider == "anthropic" or (not provider and os.getenv("ANTHROPIC_API_KEY")):
        return AnthropicLLM(os.environ["ANTHROPIC_API_KEY"], model or "claude-sonnet-5-5")
    if provider == "openai" or (not provider and os.getenv("OPENAI_API_KEY")):
        return OpenAICompatLLM(os.environ["OPENAI_API_KEY"], model or "gpt-4o-mini",
                               os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    return ExtractiveLLM()
