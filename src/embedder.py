"""
embedder.py
Embeds document chunks using sentence-transformers and stores in ChromaDB.
"""
import chromadb
from sentence_transformers import SentenceTransformer
import hashlib

MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_PATH = "./chroma_db"

_model = None
_client = None


def get_model():
    global _model
    if _model is None:
        print("Loading embedding model (first time only)...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_or_create_collection(collection_name: str = "documents"):
    client = get_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )


def embed_and_store(chunks: list[dict], collection_name: str = "documents") -> int:
    """
    Embeds chunks and stores them in ChromaDB.
    Returns number of chunks stored.
    """
    model = get_model()
    collection = get_or_create_collection(collection_name)

    texts = [chunk["content"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    ids = [
        hashlib.md5(f"{chunk['source']}_{chunk['chunk_index']}".encode()).hexdigest()
        for chunk in chunks
    ]

    metadatas = [
        {
            "source": chunk["source"],
            "source_type": chunk["source_type"],
            "name": chunk["name"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )

    return len(chunks)


def query_collection(query: str, n_results: int = 5, collection_name: str = "documents") -> list[dict]:
    """
    Embeds the query and retrieves top-n most similar chunks.
    """
    model = get_model()
    collection = get_or_create_collection(collection_name)

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    return [
        {
            "content": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "name": results["metadatas"][0][i]["name"],
            "score": round(1 - results["distances"][0][i], 3)
        }
        for i in range(len(results["documents"][0]))
    ]


def clear_collection(collection_name: str = "documents"):
    """Deletes and recreates the collection — used for fresh ingestion."""
    client = get_client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    return get_or_create_collection(collection_name)