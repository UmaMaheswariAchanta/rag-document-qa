# RAG Document Q&A System

An end-to-end Retrieval-Augmented Generation (RAG) application that lets you 
upload documents and ask questions in natural language.

## Features
- Ingest **PDFs**, **URLs**, and **plain text**
- Local embeddings via `sentence-transformers` (all-MiniLM-L6-v2)
- Vector storage with **ChromaDB**
- LLM answers via **Groq** (Llama 3.3 70B) — free, fast inference
- **FastAPI** REST backend with 6 endpoints
- **Streamlit** chat UI
- Grounded answers — explicitly says when answer isn't in documents

## Tech Stack
| Component | Tool |
|---|---|
| LLM | Groq (Llama 3.3 70B) |
| Embeddings | sentence-transformers (local) |
| Vector DB | ChromaDB |
| Backend | FastAPI |
| Frontend | Streamlit |

## Run Locally
```bash
pip install -r requirements.txt

# Terminal 1 — API
uvicorn api.main:app --reload

# Terminal 2 — UI
streamlit run frontend/app.py
```

Set your `GROQ_API_KEY` in a `.env` file.

## Architecture
```
Document (PDF/URL/Text)
       ↓
  Document Loader
       ↓
    Chunker (500 char chunks, 50 overlap)
       ↓
  Embedder (sentence-transformers → ChromaDB)
       ↓
  Query → Retrieve top-5 chunks → Groq LLM → Grounded Answer
```