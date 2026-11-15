import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_text
from app.index import BM25Index
from app.rag import NO_ANSWER, RAG

DOC = (Path(__file__).parent.parent / "sample_docs" / "acme-cloud-handbook.md").read_text()


class RecordingLLM:
    """Fake LLM that records prompts and echoes a cited answer."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def complete(self, system, user):
        self.calls.append(user)
        return "Answer based on the docs [1]."


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add(chunk_text("handbook.md", DOC, max_words=80, overlap_words=20))
    return idx


def test_chunking_overlaps_and_covers_text():
    chunks = chunk_text("d", " ".join(f"w{i}" for i in range(500)), max_words=100, overlap_words=20)
    assert len(chunks) >= 5
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20], "neighbouring chunks should overlap"
    assert "w499" in chunks[-1].text


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("d", "text", max_words=10, overlap_words=10)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Can I get a refund?", "refund"),
        ("Do you support SSO single sign-on?", "SSO"),
        ("What is the API rate limit?", "requests per minute"),
        ("How much does the Pro plan cost?", "$79"),
    ],
)
def test_retrieval_finds_the_right_section(index, question, expected):
    top = index.search(question, k=1)[0].chunk.text
    assert expected in top


def test_off_topic_question_is_refused_without_calling_llm(index):
    llm = RecordingLLM()
    a = RAG(index, llm).ask("Do you sell pizza delivery?")
    assert a.text == NO_ANSWER
    assert not a.grounded and a.sources == []
    assert llm.calls == [], "the model must not be asked when nothing relevant was retrieved"


def test_answer_includes_numbered_sources(index):
    llm = RecordingLLM()
    a = RAG(index, llm).ask("What is the refund policy?")
    assert a.grounded
    assert a.sources[0]["n"] == 1 and a.sources[0]["doc"] == "handbook.md"
    assert "[1] (handbook.md)" in llm.calls[0]


def test_index_persistence_roundtrip(index, tmp_path):
    p = tmp_path / "idx.json"
    index.save(p)
    loaded = BM25Index.load(p)
    assert len(loaded) == len(index)
    assert loaded.search("refund", 1)[0].chunk.text == index.search("refund", 1)[0].chunk.text


def test_api_upload_chat_and_admin_key(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ADMIN_KEY", "secret")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    import app.main as main

    main = importlib.reload(main)
    client = TestClient(main.app)

    files = {"file": ("handbook.md", DOC.encode(), "text/markdown")}
    assert client.post("/documents", files=files).status_code == 401
    r = client.post("/documents", files=files, headers={"X-Admin-Key": "secret"})
    assert r.status_code == 200 and r.json()["chunks"] > 0

    r = client.post("/chat", json={"question": "How long do refunds take to process?"})
    body = r.json()
    assert body["grounded"] is True
    assert "5 business days" in body["answer"]  # extractive fallback quotes the doc

    r = client.post("/chat", json={"question": "Do you sell pizza?"})
    assert r.json()["grounded"] is False

    assert client.post("/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")},
                       headers={"X-Admin-Key": "secret"}).status_code == 415
