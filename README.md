# RAG Docs Chatbot: an AI assistant that answers from YOUR documents

Upload your PDFs, docs or FAQs, then drop **one line of code** on your website. Visitors get instant, accurate answers **with citations**. When the answer isn't in your documents, the bot says so instead of making something up.

> Open-source demo project by [Saad Rupai](https://github.com/saadrupai), a backend engineer who builds AI agents, chatbots and automations.

![Demo: chatbot answering from company docs](docs/demo.jpg)

## Features

- **Answers only from your content.** Retrieval-augmented generation (RAG) over your uploaded documents.
- **Citations** on every answer (`[1]`, `[2]`), showing which source each sentence came from.
- **Honest "I don't know".** A retrieval guardrail means the model is never even called when your docs don't cover the question, so it can't hallucinate an answer.
- **Embeddable widget.** One `<script>` tag adds the chat bubble to any site (WordPress, Webflow, Shopify, React and so on).
- **Any AI provider:** Claude (Anthropic), OpenAI, or any OpenAI-compatible API (OpenRouter, Groq, Azure, local models).
- **Works with no API key.** An offline extractive mode picks the best sentences from your docs, so you can demo it for free.
- **Admin API** to upload, replace and delete documents (PDF, Markdown, TXT, CSV), protected by an admin key.
- **Lightweight.** BM25 retrieval with no vector database or embedding costs, behind a `Retriever` interface so you can swap in pgvector or embeddings later.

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
upload → extract text → split into overlapping chunks → BM25 index (persisted to disk)
question → retrieve top chunks → guardrail (weak match? say "I don't know")
         → LLM answers ONLY from numbered sources, citing [n] → answer + sources
```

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

The tests cover chunk overlap, retrieval accuracy on real questions, refusing off-topic questions without calling the LLM, citations, index persistence, upload authentication and file-type validation.

## Want a chatbot like this for your business?

I build custom AI chatbots and agents trained on your documents, website or database, deployed on your site, Slack or WhatsApp. You can reach me on [Fiverr](https://www.fiverr.com/saadrupai69).

MIT License
