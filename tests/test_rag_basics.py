from langchain_core.documents import Document

from src.chunking import chunk_documents
from src.rag_chain import format_context


def test_chunking_adds_chunk_ids():
    docs = [Document(page_content="Hello world", metadata={"source": "doc.txt"})]
    chunks = chunk_documents(docs, chunk_size=50, chunk_overlap=0)
    assert chunks
    assert all("chunk_id" in doc.metadata for doc in chunks)


def test_format_context_outputs_sources():
    docs = [
        Document(
            page_content="Sample text",
            metadata={"source": "doc.txt", "page": 1, "chunk_id": 0},
        )
    ]
    context, sources = format_context(docs)
    assert "doc.txt" in context
    assert sources == ["doc.txt page 1 chunk 0"]
