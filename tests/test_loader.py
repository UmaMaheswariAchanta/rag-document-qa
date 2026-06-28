from src.document_loader import load_document
from src.chunker import chunk_document
from src.embedder import embed_and_store, query_collection, clear_collection
from src.retriever import answer_question

print("=== Full RAG Pipeline Test ===\n")

print("Step 1: Loading document...")
result = load_document("https://en.wikipedia.org/wiki/Machine_learning", "url")
print(f"Loaded {result['char_count']} characters\n")

print("Step 2: Chunking...")
chunks = chunk_document(result)
print(f"Created {len(chunks)} chunks\n")

print("Step 3: Embedding and storing...")
clear_collection()
embed_and_store(chunks)
print("Stored in ChromaDB\n")

print("Step 4: Answering questions...\n")

questions = [
    "What is supervised learning?",
    "What are the main types of machine learning?",
    "How does reinforcement learning work?"
]

for q in questions:
    print(f"Q: {q}")
    result = answer_question(q)
    print(f"A: {result['answer'][:400]}")
    print(f"Sources: {result['sources']}")
    print(f"Chunks used: {result['chunks_used']}\n")
    print("-" * 60 + "\n")