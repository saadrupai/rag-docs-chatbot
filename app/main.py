"""FastAPI app: upload documents, chat with them, and serve an embeddable widget."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

from .chunking import chunk_text
from .index import BM25Index
from .llm import from_env
from .rag import RAG

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
INDEX_PATH = DATA / "index.json"
ADMIN_KEY = os.getenv("ADMIN_KEY", "")
MAX_UPLOAD = 10 * 1024 * 1024

index = BM25Index.load(INDEX_PATH)
rag = RAG(index, from_env())

app = FastAPI(title="RAG Docs Chatbot", version="1.0")
app.add_middleware(  # the widget is embedded on customer websites
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def require_admin(x_admin_key: str = Header(default="")) -> None:
    if ADMIN_KEY and x_admin_key != ADMIN_KEY:
        raise HTTPException(401, "invalid admin key")


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "chunks": len(index), "documents": len(index.doc_ids()), "llm": rag.llm.name}


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    a = rag.ask(body.question)
    return {"answer": a.text, "grounded": a.grounded, "sources": a.sources}


@app.get("/documents", dependencies=[Depends(require_admin)])
def list_documents() -> dict:
    return {"documents": index.doc_ids()}


@app.post("/documents", dependencies=[Depends(require_admin)])
async def upload(file: UploadFile = File(...)) -> dict:
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (max 10 MB)")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "document")
    text = extract_text(name, raw)
    if not text.strip():
        raise HTTPException(422, "no extractable text (scanned PDFs need OCR first)")
    index.remove_doc(name)  # re-upload replaces the old version
    chunks = chunk_text(name, text)
    index.add(chunks)
    index.save(INDEX_PATH)
    return {"document": name, "chunks": len(chunks)}


@app.delete("/documents/{name}", dependencies=[Depends(require_admin)])
def delete(name: str) -> dict:
    removed = index.remove_doc(name)
    if not removed:
        raise HTTPException(404, "document not found")
    index.save(INDEX_PATH)
    return {"deleted": name, "chunks": removed}


def extract_text(name: str, raw: bytes) -> str:
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if name.lower().endswith((".txt", ".md", ".markdown", ".csv")):
        return raw.decode("utf-8", errors="replace")
    raise HTTPException(415, "supported types: .pdf, .txt, .md, .csv")


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def demo_page() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")
