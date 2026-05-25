import logging
import shutil
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.chunking import chunk_documents
from src.ingest import load_documents_from_dir, load_documents_from_files
from src.llm import get_llm
from src.memory import build_memory
from src.rag_chain import format_context, stream_answer
from src.retriever import build_retriever, filter_results_by_score
from src.utils import DATA_DIR, VECTOR_STORE_DIR, ensure_directories, get_env, load_environment, setup_logging


def initialize_state():
    if "memory" not in st.session_state:
        st.session_state.memory = build_memory()
    if "llm" not in st.session_state:
        st.session_state.llm = get_llm()
    if "retriever" not in st.session_state:
        documents = load_documents_from_dir(DATA_DIR)
        chunks = chunk_documents(documents)
        st.session_state.retriever = build_retriever(
            chunks,
            VECTOR_STORE_DIR,
            k=int(get_env("TOP_K", "5")),
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []
    if "last_chunks" not in st.session_state:
        st.session_state.last_chunks = []


def persist_uploads(files):
    saved_paths = []
    for uploaded in files:
        target = DATA_DIR / uploaded.name
        counter = 1
        while target.exists():
            target = DATA_DIR / f"{target.stem}_{counter}{target.suffix}"
            counter += 1
        target.write_bytes(uploaded.getvalue())
        saved_paths.append(target)
    return saved_paths


def rebuild_index():
    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    documents = load_documents_from_dir(DATA_DIR)
    chunks = chunk_documents(documents)
    st.session_state.retriever = build_retriever(
        chunks,
        VECTOR_STORE_DIR,
        k=int(get_env("TOP_K", "5")),
    )


def retrieve_documents(query: str):
    if st.session_state.retriever is None:
        return []
    scored = st.session_state.retriever.search_with_scores(query)
    docs = filter_results_by_score(scored)
    if not docs:
        docs = st.session_state.retriever.similarity_search(query)
    return docs


def main():
    load_environment()
    ensure_directories()
    setup_logging()
    logging.getLogger("streamlit").setLevel(logging.WARNING)

    st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")
    st.title("Context Aware RAG Chatbot")

    initialize_state()

    with st.sidebar:
        st.header("Controls")
        uploads = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Add documents", use_container_width=True):
            if not uploads:
                st.warning("Upload at least one document.")
            else:
                saved_paths = persist_uploads(uploads)
                docs = load_documents_from_files(saved_paths)
                chunks = chunk_documents(docs)
                if st.session_state.retriever is None:
                    st.session_state.retriever = build_retriever(
                        chunks,
                        VECTOR_STORE_DIR,
                        k=int(get_env("TOP_K", "5")),
                    )
                else:
                    st.session_state.retriever.add_documents(chunks)
                st.success("Documents added and indexed.")

        if st.button("Rebuild index", use_container_width=True):
            rebuild_index()
            st.success("Vector index rebuilt.")

        if st.button("Clear memory", use_container_width=True):
            st.session_state.memory = build_memory()
            st.session_state.chat_history = []
            st.success("Conversation memory cleared.")

        st.divider()
        st.caption("Tip: Store files in data/docs/ for auto-load.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input("Ask a question about your documents")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        docs = retrieve_documents(user_input)
        _, sources = format_context(docs)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            with st.spinner("Generating response..."):
                if not docs:
                    answer = "I don't know based on the provided documents."
                    st.session_state.memory.chat_memory.add_user_message(user_input)
                    st.session_state.memory.chat_memory.add_ai_message(answer)
                else:
                    answer = ""
                    for token in stream_answer(
                        user_input,
                        st.session_state.llm,
                        st.session_state.memory,
                        docs,
                    ):
                        answer += token
                        placeholder.markdown(answer)

                if sources:
                    source_text = "Sources: " + " | ".join(sources)
                else:
                    source_text = "Sources: None"

                final_answer = f"{answer.strip()}\n\n{source_text}"
                placeholder.markdown(final_answer)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": final_answer}
        )
        st.session_state.last_sources = sources
        st.session_state.last_chunks = docs

    if st.session_state.last_sources:
        with st.expander("Source viewer", expanded=False):
            for source in st.session_state.last_sources:
                st.write(source)

    if st.session_state.last_chunks:
        with st.expander("Retrieved chunks", expanded=False):
            for doc in st.session_state.last_chunks:
                st.markdown(f"**{doc.metadata.get('source', 'unknown')}**")
                st.caption(doc.page_content)


if __name__ == "__main__":
    main()
