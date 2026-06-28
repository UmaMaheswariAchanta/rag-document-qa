"""
retriever.py
Retrieves relevant chunks and calls Groq LLM to generate a grounded answer.
"""
import os
from groq import Groq
from dotenv import load_dotenv
from src.embedder import query_collection

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
MAX_CONTEXT_CHARS = 6000


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join([c["content"] for c in chunks])
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]

    return f"""You are a helpful assistant that answers questions based on the provided context.
Only use information from the context to answer. If the answer isn't in the context, say so clearly.

Context:
{context}

Question: {question}

Answer:"""


def answer_question(question: str, n_chunks: int = 5, collection_name: str = "documents") -> dict:
    """
    Full RAG pipeline: retrieve relevant chunks → build prompt → call Groq → return answer.
    """
    chunks = query_collection(question, n_results=n_chunks, collection_name=collection_name)

    if not chunks:
        return {
            "answer": "No documents found. Please ingest a document first.",
            "sources": [],
            "chunks_used": 0
        }

    prompt = build_prompt(question, chunks)

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1024
    )

    answer = response.choices[0].message.content.strip()

    sources = list({c["source"] for c in chunks})

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(chunks),
        "model": MODEL
    }