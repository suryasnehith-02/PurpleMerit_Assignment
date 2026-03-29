import os
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


def _get_embeddings() -> OpenAIEmbeddings:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Export it before building/loading the index."
        )
    return OpenAIEmbeddings(model="text-embedding-3-small")


def build_and_save_faiss_index(
    chunks: List[Document], index_dir: str = "vectorstore/index"
) -> FAISS:
    """Create and persist a FAISS index from chunked documents."""
    vectorstore = FAISS.from_documents(chunks, _get_embeddings())
    output_path = Path(index_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(output_path))
    return vectorstore


def load_faiss_index(index_dir: str = "vectorstore/index") -> FAISS:
    """Load persisted FAISS index."""
    path = Path(index_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {path.resolve()}. Run build_index.py first."
        )
    return FAISS.load_local(
        str(path),
        _get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def query_faiss_index(query: str, k: int = 4, index_dir: str = "vectorstore/index") -> List[Document]:
    """Load local FAISS index and run similarity search."""
    vectorstore = load_faiss_index(index_dir=index_dir)
    return vectorstore.similarity_search(query, k=k)
