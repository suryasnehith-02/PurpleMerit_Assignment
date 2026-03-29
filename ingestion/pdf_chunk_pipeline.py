import json
import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_pdf_documents(data_dir: str = "data") -> List[Document]:
    """Load all PDFs recursively from data directory."""
    base_path = Path(data_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Data directory not found: {base_path.resolve()}")

    pdf_paths = sorted(base_path.rglob("*.pdf"))
    if not pdf_paths:
        raise ValueError(f"No PDF files found in: {base_path.resolve()}")

    documents: List[Document] = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page_doc in pages:
            page_doc.page_content = clean_text(page_doc.page_content)
            page_doc.metadata["source"] = str(pdf_path)
            page_doc.metadata["page_number"] = page_doc.metadata.get("page", 0) + 1
            documents.append(page_doc)
    return documents


def split_into_chunks(
    documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 100
) -> List[Document]:
    """Split documents into chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    return chunks


def save_chunks_jsonl(chunks: List[Document], output_path: str) -> None:
    """Store chunks and metadata to JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for idx, chunk in enumerate(chunks):
            row = {
                "chunk_id": idx,
                "text": chunk.page_content,
                "source": chunk.metadata.get("source"),
                "page_number": chunk.metadata.get("page_number"),
            }
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    documents = load_pdf_documents(data_dir="data")
    chunks = split_into_chunks(documents, chunk_size=500, chunk_overlap=100)
    save_chunks_jsonl(chunks, output_path="data/chunks_with_metadata.jsonl")
    print(f"Saved {len(chunks)} chunks to data/chunks_with_metadata.jsonl")


if __name__ == "__main__":
    main()
