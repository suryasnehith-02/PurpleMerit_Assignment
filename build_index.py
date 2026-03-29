from ingestion.chunker import chunk_documents
from ingestion.document_loader import load_documents
from vectorstore.faiss_store import build_and_save_faiss_index


def main() -> None:
    docs = load_documents(data_dir="data")
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)
    build_and_save_faiss_index(chunks, index_dir="vectorstore/index")
    print(f"Built FAISS index with {len(chunks)} chunks at vectorstore/index")


if __name__ == "__main__":
    main()
