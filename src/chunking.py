from langchain.text_splitter import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size: int = 800, chunk_overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, doc in enumerate(chunks):
        doc.metadata["chunk_id"] = index
    return chunks
