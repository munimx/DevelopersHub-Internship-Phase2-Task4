import logging
from pathlib import Path

from .embeddings import get_embeddings
from .vector_store import VectorStore
from .utils import get_env

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, vector_store: VectorStore, k: int = 5):
        self.vector_store = vector_store
        self.k = k

    def add_documents(self, documents):
        self.vector_store.add_documents(documents)

    def search(self, query: str):
        return self.vector_store.similarity_search(query, k=self.k)

    def similarity_search(self, query: str, k: int | None = None):
        return self.vector_store.similarity_search(query, k=k or self.k)

    def search_with_scores(self, query: str):
        return self.vector_store.similarity_search_with_score(query, k=self.k)


def build_retriever(documents, persist_dir: Path, k: int = 5):
    embeddings = get_embeddings()
    vector_store = VectorStore.load(embeddings, persist_dir)
    if vector_store is None:
        if not documents:
            logger.info("No documents available to build a vector store.")
            return None
        vector_store = VectorStore.build(documents, embeddings, persist_dir)
    return Retriever(vector_store, k=k)


def filter_results_by_score(results):
    score_threshold = float(get_env("SCORE_THRESHOLD", "0.7"))
    filtered = []
    for doc, score in results:
        if score <= score_threshold:
            filtered.append(doc)
    return filtered
