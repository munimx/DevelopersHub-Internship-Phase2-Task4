import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader

from .utils import list_supported_files

logger = logging.getLogger(__name__)


def _load_document(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".md":
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path}")

    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("source", str(path))
    return docs


def load_documents_from_dir(directory: Path):
    docs = []
    for path in list_supported_files(directory):
        try:
            docs.extend(_load_document(path))
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)
    return docs


def load_documents_from_files(paths: list[Path]):
    docs = []
    for path in paths:
        docs.extend(_load_document(path))
    return docs
