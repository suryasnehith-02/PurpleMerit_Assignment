from pathlib import Path
from typing import List

from langchain_community.document_loaders import BSHTMLLoader, PyPDFLoader
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm"}


def load_documents(data_dir: str = "data") -> List[Document]:
    """Load all supported documents recursively from the data directory."""
    base_path = Path(data_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Data directory not found: {base_path.resolve()}")

    docs: List[Document] = []
    for path in base_path.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = BSHTMLLoader(str(path), open_encoding="utf-8")

        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source"] = str(path)
        docs.extend(loaded)

    if not docs:
        raise ValueError(
            f"No PDF/HTML files found under: {base_path.resolve()}. "
            "Add files to data/ and run again."
        )

    return docs
