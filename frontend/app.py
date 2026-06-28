"""
app.py
Streamlit frontend for the RAG Document Q&A system.
"""
import streamlit as st
import requests
import tempfile
import os

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Document Q&A")
st.caption("Upload documents and ask questions — powered by Groq (Llama 3.3 70B) + ChromaDB")

# sidebar — document ingestion
with st.sidebar:
    st.header("Ingest Documents")
    st.caption("Add documents to query against")

    source_type = st.radio("Document source", ["URL", "PDF", "Text"])
    clear_existing = st.checkbox("Clear existing documents first", value=False)

    if source_type == "URL":
        url = st.text_input("Enter a URL", placeholder="https://en.wikipedia.org/wiki/...")
        if st.button("Ingest URL", type="primary"):
            if not url:
                st.error("Please enter a URL")
            else:
                with st.spinner("Loading and embedding..."):
                    try:
                        resp = requests.post(f"{API_URL}/ingest/url", json={
                            "url": url,
                            "clear_existing": clear_existing
                        })
                        data = resp.json()
                        if resp.status_code == 200:
                            st.success(f"Ingested {data['chunks_stored']} chunks from URL")
                        else:
                            st.error(f"Error: {data.get('detail', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")

    elif source_type == "PDF":
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        if st.button("Ingest PDF", type="primary"):
            if not uploaded_file:
                st.error("Please upload a PDF file")
            else:
                with st.spinner("Processing PDF..."):
                    try:
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                        resp = requests.post(
                            f"{API_URL}/ingest/pdf",
                            files=files,
                            params={"clear_existing": clear_existing}
                        )
                        data = resp.json()
                        if resp.status_code == 200:
                            st.success(f"Ingested {data['chunks_stored']} chunks from {uploaded_file.name}")
                        else:
                            st.error(f"Error: {data.get('detail', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")

    elif source_type == "Text":
        text_name = st.text_input("Document name", placeholder="my-document")
        text_content = st.text_area("Paste your text here", height=200)
        if st.button("Ingest Text", type="primary"):
            if not text_content:
                st.error("Please enter some text")
            else:
                with st.spinner("Embedding text..."):
                    try:
                        resp = requests.post(f"{API_URL}/ingest/text", json={
                            "text": text_content,
                            "name": text_name or "manual_input",
                            "clear_existing": clear_existing
                        })
                        data = resp.json()
                        if resp.status_code == 200:
                            st.success(f"Ingested {data['chunks_stored']} chunks")
                        else:
                            st.error(f"Error: {data.get('detail', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")

    st.divider()
    if st.button("Clear all documents", type="secondary"):
        try:
            resp = requests.delete(f"{API_URL}/collection")
            if resp.status_code == 200:
                st.success("All documents cleared")
            else:
                st.error("Failed to clear documents")
        except Exception as e:
            st.error(f"Connection error: {e}")

# main area — Q&A
st.header("Ask a Question")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(s)

question = st.chat_input("Ask something about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(f"{API_URL}/ask", json={
                    "question": question,
                    "n_chunks": 5
                })
                data = resp.json()
                if resp.status_code == 200:
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    chunks_used = data.get("chunks_used", 0)

                    st.write(answer)
                    st.caption(f"Model: {data.get('model', 'unknown')} · Chunks used: {chunks_used}")

                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.caption(s)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                else:
                    err = data.get("detail", "Unknown error")
                    st.error(f"Error: {err}")
            except Exception as e:
                st.error(f"Connection error — is the API running? ({e})")