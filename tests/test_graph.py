"""GraphRAG tests. Entity extraction runs offline; the Neo4j tests run only when
NEO4J_TEST_URL is set, e.g.
    NEO4J_TEST_URL=bolt://localhost:7687 NEO4J_TEST_PASSWORD=ragpassword pytest
"""

import os
from pathlib import Path

import pytest

from app.chunking import Chunk, chunk_text
from app.embeddings import HashingEmbedder
from app.graph_index import build_entity_vocab, entities_in_question, extract_entities

DOC = (Path(__file__).parent.parent / "sample_docs" / "acme-cloud-handbook.md").read_text()


def test_extracts_acronyms_and_capitalised_phrases():
    ents = extract_entities("The Enterprise plan adds SSO with SAML. Deploy in EU West (Frankfurt). Pay with American Express.")
    assert {"enterprise", "sso", "saml", "eu west", "frankfurt", "american express"} <= ents


def test_ignores_sentence_openers_and_heading_words():
    ents = extract_entities("## Refund policy New customers can request a refund. Each key is shown once.")
    assert not ents & {"refund", "new", "each", "refund policy new"}


def test_sentence_start_word_kept_when_known():
    assert "enterprise" in extract_entities("Enterprise customers get phone support.", known={"enterprise"})
    assert "enterprise" not in extract_entities("Enterprise customers get phone support.")


def test_question_entities_match_case_insensitively():
    vocab = build_entity_vocab(chunk_text("h.md", DOC, max_words=60, overlap_words=15))
    assert {"pro", "api"} <= vocab
    assert entities_in_question("what does the pro plan cost and what's the api limit?", vocab) >= {"pro", "api"}
    assert entities_in_question("do you sell pizza?", vocab) == set()


NEO4J = os.getenv("NEO4J_TEST_URL")


@pytest.fixture
def graph():
    from app.graph_index import Neo4jGraphIndex

    g = Neo4jGraphIndex(NEO4J, os.getenv("NEO4J_TEST_USER", "neo4j"), os.getenv("NEO4J_TEST_PASSWORD", ""),
                        HashingEmbedder(), min_cosine=0.1, label_prefix="Test", max_entity_share=0.5)
    g.drop()
    yield g
    g.drop()
    g.close()


@pytest.mark.skipif(not NEO4J, reason="set NEO4J_TEST_URL to run")
def test_neo4j_graph_build_search_and_remove(graph):
    chunks = chunk_text("handbook.md", DOC, max_words=60, overlap_words=15)
    graph.add(chunks)
    graph.add(chunks[:1])  # idempotent upsert
    assert len(graph) == len(chunks) and graph.doc_ids() == ["handbook.md"]
    assert ("enterprise", 4) <= max(graph.entity_stats(), key=lambda kv: kv[1])

    hits = graph.search("What does the Pro plan cost and what is its API rate limit?", 4)
    texts = " ".join(h.chunk.text for h in hits)
    assert "$79" in texts and "1,000 requests per minute" in texts
    assert all(-1.0 <= h.meta["cosine"] <= 1.0 for h in hits), "cosine must be on the raw [-1, 1] scale"
    assert any("pro" in h.meta["entities"] for h in hits)

    assert graph.remove_doc("handbook.md") == len(chunks)
    assert len(graph) == 0 and graph.entity_stats() == []


@pytest.mark.skipif(not NEO4J, reason="set NEO4J_TEST_URL to run")
def test_neo4j_guardrail_uses_cosine(graph):
    graph.add([Chunk("d", 0, "Refunds are processed within 5 business days.")])
    graph.min_cosine = 0.99
    assert not graph.is_confident(graph.search("refund", 2))
    graph.min_cosine = -1.0
    assert graph.is_confident(graph.search("refund", 2))
