"""Tests for embeddings, vector search, hybrid retrieval, the corpus and eval metrics.

Uses the deterministic HashingEmbedder so tests run offline and fast. The pgvector test
runs only when PGVECTOR_TEST_DSN is set, e.g.
    PGVECTOR_TEST_DSN=postgresql://rag:rag@localhost:5433/rag pytest
"""

import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.chunking import Chunk, chunk_text
from app.corpus import Corpus
from app.embeddings import HashingEmbedder, normalize
from app.hybrid import HybridRetriever
from app.index import BM25Index, Hit
from app.rag import NO_ANSWER, RAG
from app.vector_index import MemoryVectorIndex

DOC = (Path(__file__).parent.parent / "sample_docs" / "acme-cloud-handbook.md").read_text()


@pytest.fixture
def chunks():
    return chunk_text("handbook.md", DOC, max_words=60, overlap_words=15)


@pytest.fixture
def emb():
    return HashingEmbedder()


def test_hashing_embedder_is_normalised_and_deterministic(emb):
    a, b = emb.embed(["refund policy", "refund policy"])
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_memory_vector_search_finds_matching_chunk(emb, chunks):
    idx = MemoryVectorIndex(emb)
    idx.add(chunks)
    top = idx.search("refund within 14 days of first payment", k=1)[0]
    assert "refund" in top.chunk.text.lower()
    assert -1.0 <= top.score <= 1.0 and top.meta["cosine"] == top.score


def test_memory_vector_remove_and_persist(emb, chunks, tmp_path):
    idx = MemoryVectorIndex(emb)
    idx.add(chunks + [Chunk("other.md", 0, "unrelated text about llamas")])
    assert idx.remove_doc("other.md") == 1
    assert idx.doc_ids() == ["handbook.md"]

    p = tmp_path / "vectors.json"
    idx.save(p)
    loaded = MemoryVectorIndex.load(p, emb)
    assert len(loaded) == len(idx)
    assert loaded.search("refund", 1)[0].chunk == idx.search("refund", 1)[0].chunk

    # Vectors from a different model must not be reused.
    assert len(MemoryVectorIndex.load(p, HashingEmbedder(dim=64))) == 0


def test_vector_guardrail_uses_cosine_threshold(emb, chunks):
    idx = MemoryVectorIndex(emb, min_cosine=0.99)
    idx.add(chunks)
    assert not idx.is_confident(idx.search("refund", 4))
    assert not idx.is_confident([])


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k=4):
        return [Hit(h.chunk, h.score, dict(h.meta)) for h in self.hits][:k]


def _c(i):
    return Chunk("d", i, f"chunk {i}")


def test_rrf_rewards_agreement_between_retrievers():
    bm25 = StubRetriever([Hit(_c(1), 9.0, {"bm25": 9.0}), Hit(_c(2), 5.0, {"bm25": 5.0})])
    vec = StubRetriever([Hit(_c(2), 0.8, {"cosine": 0.8}), Hit(_c(3), 0.7, {"cosine": 0.7})])
    hits = HybridRetriever(bm25, vec, cosine_min=0.75).search("q", k=3)
    assert [h.chunk.index for h in hits][0] == 2, "ranked by both retrievers, so it should win"
    assert hits[0].meta == {"bm25": 5.0, "bm25_rank": 2, "cosine": 0.8, "cosine_rank": 1}


def test_hybrid_guardrail_ignores_keyword_only_matches():
    bm25 = StubRetriever([Hit(_c(1), 9.0, {"bm25": 9.0})])
    vec = StubRetriever([Hit(_c(1), 0.4, {"cosine": 0.4})])
    h = HybridRetriever(bm25, vec, cosine_min=0.6)
    assert not h.is_confident(h.search("weather in Frankfurt", 4))
    vec.hits = [Hit(_c(1), 0.7, {"cosine": 0.7})]
    assert h.is_confident(h.search("which regions", 4))


class FakeReranker:
    name = "fake"

    def rerank(self, query, hits, k):
        return sorted(hits, key=lambda h: h.chunk.index, reverse=True)[:k]


def test_hybrid_applies_reranker():
    bm25 = StubRetriever([Hit(_c(1), 9.0, {"bm25": 9.0}), Hit(_c(5), 1.0, {"bm25": 1.0})])
    vec = StubRetriever([Hit(_c(1), 0.9, {"cosine": 0.9})])
    hits = HybridRetriever(bm25, vec, reranker=FakeReranker()).search("q", k=1)
    assert hits[0].chunk.index == 5


def test_rag_refuses_when_vector_evidence_is_weak(emb, chunks):
    idx = MemoryVectorIndex(emb, min_cosine=0.99)
    idx.add(chunks)

    class NoCallLLM:
        name, last_usage = "x", {}

        def complete(self, s, u):
            raise AssertionError("LLM must not be called")

    a = RAG(idx, NoCallLLM()).ask("Do you sell pizza?")
    assert a.text == NO_ANSWER and not a.grounded


def test_corpus_syncs_vectors_from_bm25_and_persists(tmp_path, emb, chunks):
    c = Corpus(tmp_path, mode="hybrid", embedder=emb, min_cosine=0.1)
    c.add(chunks)
    c.save()
    assert (tmp_path / "index.json").exists() and (tmp_path / "vectors.json").exists()

    # Delete the vector cache: a fresh corpus must rebuild it from the BM25 chunks.
    (tmp_path / "vectors.json").unlink()
    c2 = Corpus(tmp_path, mode="hybrid", embedder=emb, min_cosine=0.1)
    assert len(c2.vector) == len(chunks)
    assert c2.remove_doc("handbook.md") == len(chunks)
    assert len(c2.vector) == 0 and len(c2) == 0
    assert "hybrid" in c2.description


def test_corpus_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError):
        Corpus(tmp_path, mode="magic")


def test_api_runs_in_hybrid_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ADMIN_KEY", "secret")
    monkeypatch.setenv("RETRIEVER", "hybrid")
    monkeypatch.setenv("EMBEDDER", "hashing")
    monkeypatch.setenv("MIN_COSINE", "0.2")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    import app.main as main

    main = importlib.reload(main)
    client = TestClient(main.app)
    r = client.post("/documents", files={"file": ("handbook.md", DOC.encode(), "text/markdown")},
                    headers={"X-Admin-Key": "secret"})
    assert r.status_code == 200
    health = client.get("/health").json()
    assert health["retriever"].startswith("hybrid (MemoryVectorIndex, hashing")
    body = client.post("/chat", json={"question": "How long do refunds take to process?"}).json()
    assert body["grounded"] and "5 business days" in body["answer"]


def test_eval_metrics():
    from eval.run import first_relevant_rank, sweep, Case, Row

    hits = [Hit(Chunk("d", 0, "alpha"), 1.0), Hit(Chunk("d", 1, "Full refund within 14 days"), 0.5)]
    assert first_relevant_rank(hits, ["full refund"]) == 2
    assert first_relevant_rank(hits, ["missing"]) is None

    def row(kind, score):
        return Row(Case("i", kind, "q", [], []), None, True, score, 1.0)

    rows = [row("lexical", 0.8), row("lexical", 0.7), row("unanswerable", 0.5), row("unanswerable", 0.65)]
    best, table = sweep(rows, 0.4, 0.9, 0.05)
    assert best == 0.7  # keeps both answerable, refuses both unanswerable
    assert table[0] == (0.4, 100.0, 0.0)


@pytest.mark.skipif(not os.getenv("PGVECTOR_TEST_DSN"), reason="set PGVECTOR_TEST_DSN to run")
def test_pgvector_roundtrip(emb, chunks):
    from app.vector_index import PgVectorIndex

    idx = PgVectorIndex(os.environ["PGVECTOR_TEST_DSN"], emb, table="test_chunks", min_cosine=0.1)
    idx.drop()
    idx = PgVectorIndex(os.environ["PGVECTOR_TEST_DSN"], emb, table="test_chunks", min_cosine=0.1)
    try:
        idx.add(chunks)
        idx.add(chunks[:1])  # upsert, not duplicate
        assert len(idx) == len(chunks)
        mem = MemoryVectorIndex(emb)
        mem.add(chunks)
        q = "refund within 14 days of first payment"
        assert idx.search(q, 1)[0].chunk == mem.search(q, 1)[0].chunk
        assert abs(idx.search(q, 1)[0].score - mem.search(q, 1)[0].score) < 1e-4
        assert idx.remove_doc("handbook.md") == len(chunks)
    finally:
        idx.drop()
