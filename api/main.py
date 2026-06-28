"""
main.py
FastAPI backend exposing RAG pipeline as REST endpoints.
"""
import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from src.document_loader import load_document
from src.chunker import chunk_document
from src.embedder import embed_and_store, clear_collection
from src.retriever import answer_question

load_dotenv()

app = FastAPI(title="RAG Document Q&A API")


class IngestURLRequest(BaseModel):
    url: str
    clear_existing: bool = False


class IngestTextRequest(BaseModel):
    text: str
    name: str = "manual_input"
    clear_existing: bool = False


class QuestionRequest(BaseModel):
    question: str
    n_chunks: int = 5


def ingest_chunks(chunks: list[dict], clear_existing: bool):
    if clear_existing:
        clear_collection()
    stored = embed_and_store(chunks)
    return stored


@app.get("/")
def health_check():
    return {"status": "ok", "service": "RAG Document Q&A"}


@app.post("/ingest/url")
def ingest_url(request: IngestURLRequest):
    try:
        doc = load_document(request.url, "url")
        chunks = chunk_document(doc)
        stored = ingest_chunks(chunks, request.clear_existing)
        return {
            "message": "URL ingested successfully",
            "source": request.url,
            "chunks_stored": stored,
            "char_count": doc["char_count"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/pdf")
def ingest_pdf(file: UploadFile = File(...), clear_existing: bool = False):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.file.read())
            tmp_path = tmp.name

        doc = load_document(tmp_path, "pdf")
        doc["name"] = file.filename
        chunks = chunk_document(doc)
        stored = ingest_chunks(chunks, clear_existing)
        os.unlink(tmp_path)

        return {
            "message": "PDF ingested successfully",
            "filename": file.filename,
            "chunks_stored": stored,
            "char_count": doc["char_count"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/text")
def ingest_text(request: IngestTextRequest):
    try:
        doc = {
            "content": request.text,
            "source": request.name,
            "source_type": "text",
            "name": request.name,
            "char_count": len(request.text)
        }
        chunks = chunk_document(doc)
        stored = ingest_chunks(chunks, request.clear_existing)
        return {
            "message": "Text ingested successfully",
            "name": request.name,
            "chunks_stored": stored,
            "char_count": doc["char_count"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        result = answer_question(request.question, n_chunks=request.n_chunks)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection")
def clear_documents():
    try:
        clear_collection()
        return {"message": "Collection cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))