import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, store: FAISS, persist_dir: Path):
        self.store = store
        self.persist_dir = persist_dir

    @classmethod
    def load(cls, embeddings, persist_dir: Path):
        if not (persist_dir / "index.faiss").exists():
            return None
        store = FAISS.load_local(
            str(persist_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return cls(store, persist_dir)

    @classmethod
    def build(cls, documents, embeddings, persist_dir: Path):
        store = FAISS.from_documents(documents, embeddings)
        instance = cls(store, persist_dir)
        instance.persist()
        return instance

    def persist(self):
        self.store.save_local(str(self.persist_dir))

    def add_documents(self, documents):
        self.store.add_documents(documents)
        self.persist()

    def similarity_search(self, query: str, k: int = 5):
        return self.store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, k: int = 5):
        return self.store.similarity_search_with_score(query, k=k)

    def as_retriever(self, k: int = 5):
        return self.store.as_retriever(search_kwargs={"k": k})
