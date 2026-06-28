"""
document_loader.py
Handles loading documents from 3 sources: PDF files, URLs, and plain text.
"""
import fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup
from pathlib import Path


def load_pdf(file_path: str) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    if not text.strip():
        raise ValueError(f"No text extracted from PDF: {file_path}")
    return text


def load_url(url: str) -> str:
    """Scrape and extract clean text from a webpage."""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    # remove nav, footer, scripts — we want content only
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # clean up excess whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def load_text_file(file_path: str) -> str:
    """Read a plain text or markdown file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return path.read_text(encoding="utf-8")


def load_document(source: str, source_type: str) -> dict:
    """
    Unified loader — returns a dict with content and metadata.
    source_type: 'pdf' | 'url' | 'text'
    """
    if source_type == "pdf":
        content = load_pdf(source)
        name = Path(source).name
    elif source_type == "url":
        content = load_url(source)
        name = source
    elif source_type == "text":
        content = load_text_file(source)
        name = Path(source).name
    else:
        raise ValueError(f"Unknown source_type: {source_type}. Use 'pdf', 'url', or 'text'")

    return {
        "content": content,
        "source": source,
        "source_type": source_type,
        "name": name,
        "char_count": len(content)
    }