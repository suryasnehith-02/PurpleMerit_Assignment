from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 100
) -> List[Document]:
    """Split documents into overlapping chunks for robust retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    for index, doc in enumerate(chunks):
        doc.metadata["chunk_id"] = index

    return chunks
