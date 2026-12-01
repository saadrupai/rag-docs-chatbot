# RAG Docs Chatbot: an AI assistant that answers from YOUR documents

Upload your PDFs, docs or FAQs, then drop **one line of code** on your website. Visitors get instant, accurate answers **with citations**. When the answer isn't in your documents, the bot says so instead of making something up.

> Open-source demo project by [Saad Rupai](https://github.com/saadrupai), a backend engineer who builds AI agents, chatbots and automations.

![Demo: chatbot answering from company docs](docs/demo.jpg)

## Features

- **Answers only from your content.** Retrieval-augmented generation (RAG) over your uploaded documents.
- **Citations** on every answer (`[1]`, `[2]`), showing which source each sentence came from.
- **Hallucination guardrail.** If retrieval finds no strong evidence, the model is never called and the bot says the docs don't cover it, so it can't make up an answer. The threshold is calibrated with the eval suite.
- **Embeddable widget.** One `<script>` tag adds the chat bubble to any site (WordPress, Webflow, Shopify, React and so on).
- **Any AI provider:** Claude (Anthropic), OpenAI, or any OpenAI-compatible API (OpenRouter, Groq, Azure, local models).
- **Works with no API key.** An offline extractive mode picks the best sentences from your docs, so you can demo it for free.
- **Admin API** to upload, replace and delete documents (PDF, Markdown, TXT, CSV), protected by an admin key.
- **Four retrieval modes:** BM25 keyword search (zero cost), vector search (**pgvector** with an HNSW index, or in-memory), **hybrid** (BM25 + vectors fused with Reciprocal Rank Fusion) with optional **cross-encoder reranking**, and **GraphRAG on Neo4j** (vector index + entity graph).
- **Local embeddings, no API key:** `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU). OpenAI embeddings are optional.
- **Evaluation harness:** recall@k, MRR, guardrail precision, answer accuracy, LLM-as-judge faithfulness, latency and cost per query, plus a threshold sweep. See [Evaluation](#evaluation).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
ADMIN_KEY=demo uvicorn app.main:app --port 8000
```

```bash
# Upload a document
curl -X POST localhost:8000/documents -H "X-Admin-Key: demo" -F "file=@sample_docs/acme-cloud-handbook.md"

# Ask a question
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"question":"Can I get a refund?"}'
```

Open http://localhost:8000 to see the demo help-center page with the chat widget.

To use Claude or OpenAI, set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (see `.env.example`).

## Add it to your website

```html
<script src="https://YOUR-SERVER/static/widget.js"
        data-api="https://YOUR-SERVER"
        data-title="Ask us anything"
        data-color="#4f46e5"></script>
```

## API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /chat` | none | `{"question": "..."}` → `{answer, grounded, sources[]}` |
| `POST /documents` | `X-Admin-Key` | Upload PDF/MD/TXT/CSV (re-uploading replaces the document) |
| `GET /documents` | `X-Admin-Key` | List documents |
| `DELETE /documents/{name}` | `X-Admin-Key` | Remove a document |
| `GET /health` | none | Status, chunk count, active LLM |

## How it works

```
upload → extract text → split into overlapping chunks → BM25 index (JSON) + embeddings (pgvector / memory)
question → BM25 top 20 ─┐
         → vector top 20 ┴→ Reciprocal Rank Fusion → (optional) cross-encoder rerank → top k
         → guardrail: best cosine similarity below threshold? refuse without calling the LLM
         → LLM answers ONLY from numbered sources, citing [n] → answer + sources
```

### Retrieval modes

| `RETRIEVER` | How it works | Best for |
|---|---|---|
| `bm25` (default) | Keyword scoring, no embeddings | Exact terms, error codes, zero cost |
| `vector` | Embedding similarity (pgvector HNSW or in-memory) | Questions phrased differently from the docs |
| `hybrid` | BM25 + vectors fused with RRF (rank-based, so no score normalisation) | Both; the recommended setting |
| `hybrid` + `RERANK=1` | A cross-encoder re-scores the top 20 candidates | Highest precision, +~230 ms on CPU |
| `graph` | Neo4j: vector index seeds candidates, then chunks linked to entities named in the question (plans, regions, protocols) are pulled in and boosted | Relationship-heavy data; see results below |

GraphRAG stores `(:Document)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity)` plus `(:Chunk)-[:NEXT]->(:Chunk)`. Entities are extracted offline (acronyms and capitalised phrases, filtered for sentence openers); entities mentioned in more than 40% of chunks, like the company name, are ignored when linking. Run it with `docker compose --profile graph up` and `RETRIEVER=graph`.

Run hybrid search on Postgres + pgvector, fully local:

```bash
docker compose up --build        # app on :8000, Postgres 17 + pgvector
```

## Evaluation

`eval/` holds 41 questions over two documents: 12 using the docs' exact wording, 15 paraphrased ("Can I get my money back?" for the refund policy), 6 multi-hop questions whose answer spans two sections ("What does the Pro plan cost and what is its API rate limit?"), and 8 the docs can't answer, which must be refused.

```bash
python -m eval.run --sweep                                              # in-memory vectors
python -m eval.run --store pgvector --dsn postgresql://rag:rag@localhost:5433/rag
python -m eval.run --store pgvector --modes bm25,vector,hybrid,hybrid+rerank,graph   # + Neo4j
LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... python -m eval.run --judge --price-in 3 --price-out 15
```

Results with local `bge-small-en-v1.5` embeddings, pgvector and Neo4j (full report: [`eval/results/latest-pgvector-fastembed.md`](eval/results/latest-pgvector-fastembed.md)):

| Retriever | Recall@1 | Recall@4 | MRR | Paraphrased Recall@1 | Multi-hop, both facts in top 2 | Off-topic refused | p50 retrieval |
|---|---|---|---|---|---|---|---|
| BM25 | 63% | 74% | 0.680 | 33% | 83% | 38% | <1 ms |
| Vector (pgvector) | 63% | 89% | 0.758 | 47% | 50% | 75% | 6 ms |
| Hybrid (RRF) | 70% | 93% | 0.805 | 47% | **100%** | 75% | 7 ms |
| Hybrid + rerank | **81%** | **96%** | **0.874** | **67%** | **100%** | 75% | 238 ms |
| GraphRAG (Neo4j) | 63% | 89% | 0.758 | 47% | 67% | 75% | 12 ms |

What the evals changed:
- **The hybrid guardrail originally accepted any keyword match**, so "What is the weather in Frankfurt?" passed because a chunk lists the Frankfurt region. It now requires semantic evidence (cosine similarity), which raised off-topic refusals from 38% to 75%.
- **The cosine threshold (0.625) comes from the sweep**, the value that best balances answering real questions against refusing off-topic ones.
- **Reranking is a latency trade-off:** +11 points Recall@1 for ~230 ms per query, so it's opt-in.
- **GraphRAG helps vector search on multi-hop questions (50% → 67%) but doesn't beat hybrid here.** Entity links pull in the second section a question needs ("Pro" links the price and the rate limit). A two-hop version (SSO → Enterprise → Enterprise support times) was tried and removed: in FAQ-style docs one chunk mentions every plan, so co-occurrence links almost everything. Graphs pay off on relationship-rich data such as service dependency maps; for flat documents, hybrid search is the better default.
- **Neo4j rescales cosine similarity to [0, 1].** The first GraphRAG run refused no off-topic questions because the 0.625 threshold meant something else on that scale; scores are now converted back to raw cosine.

The answer-accuracy column in the report uses the offline extractive mode, which matches words rather than understanding them. Run with an LLM key and `--judge` for real answer quality and faithfulness numbers. The set is small and the threshold is tuned on it, so treat the numbers as a regression check, not a benchmark.

## Deploy

```bash
docker build -t rag-chatbot .
docker run -p 8000:8000 -e ADMIN_KEY=change-me -e ANTHROPIC_API_KEY=... -v rag-data:/data rag-chatbot
```

It runs anywhere Docker runs: Render, Railway, Fly.io, AWS or a $5 VPS.

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```

The tests cover chunk overlap, retrieval accuracy, vector search and persistence, RRF fusion, reranking, GraphRAG entity extraction and search, the hybrid guardrail, refusing off-topic questions without calling the LLM, citations, upload authentication, file-type validation and the eval metrics. The pgvector and Neo4j tests run against real databases when `PGVECTOR_TEST_DSN` / `NEO4J_TEST_URL` are set.

## Want a chatbot like this for your business?

I build custom AI chatbots and agents trained on your documents, website or database, deployed on your site, Slack or WhatsApp. You can reach me on [Fiverr](https://www.fiverr.com/saadrupai69).

MIT License
