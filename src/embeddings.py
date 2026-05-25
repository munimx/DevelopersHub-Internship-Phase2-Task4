from langchain_community.embeddings import HuggingFaceEmbeddings

from .utils import get_env


def get_embeddings():
    model_name = get_env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)
