"""
chunker.py
Splits long documents into overlapping chunks for vector storage.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_document(document: dict, chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    """
    Takes a loaded document dict and splits into chunks.
    Returns list of chunk dicts, each with content + metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_text(document["content"])

    return [
        {
            "content": chunk,
            "source": document["source"],
            "source_type": document["source_type"],
            "name": document["name"],
            "chunk_index": i,
            "total_chunks": len(chunks)
        }
        for i, chunk in enumerate(chunks)
    ]