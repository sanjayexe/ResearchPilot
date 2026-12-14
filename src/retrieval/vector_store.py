
import os

from src.retrieval.document_registry import (
    _get_collection,
    compute_file_hash,
    find_duplicate_document,
    get_registered_documents,
    register_document,
    unregister_document,
)


def create_vector_store():
    from src.retrieval.search import get_vector_store

    summary = ingest_document("data/raw/rag_research.pdf")
    vector_store = get_vector_store()

    print("\n========== VECTOR STORE READY ==========\n")
    print("Status:", summary.get("status"))
    print("Total PDF pages:", summary.get("pages"))
    print("Total chunks stored:", summary.get("chunks"))
    print("Vector database: ChromaDB")
    print("Storage location: chroma_db")

    return vector_store


def ingest_document(file_path: str) -> dict:
    """Load, split, and index a single uploaded document into ChromaDB without duplicating chunks."""
    from src.ingestion.pdf_loader import load_document
    from src.ingestion.text_splitter import split_documents
    from src.retrieval.search import get_vector_store

    file_name = os.path.basename(file_path)
    normalized_source = f"data/raw/{file_name}"
    file_hash = compute_file_hash(file_path)

    duplicate = find_duplicate_document(file_name, file_hash)
    if duplicate is not None:
        reason, existing = duplicate
        print(
            f"[Ingestion] Skipped duplicate '{file_name}' "
            f"({reason}, matches '{existing['file_name']}')."
        )
        return {
            "file_name": file_name,
            "status": "skipped",
            "reason": reason,
            "existing_file": existing["file_name"],
            "pages": existing.get("page_count", 0),
            "chunks": existing.get("chunk_count", 0),
        }

    documents = load_document(file_path)
    chunks = [
        chunk
        for chunk in split_documents(documents)
        if chunk.page_content and chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError(
            f"No extractable text was found in '{file_name}'. "
            "Please upload a text-based PDF, TXT, or MD file."
        )

    chunk_ids = []
    for idx, chunk in enumerate(chunks):
        chunk.metadata["source"] = normalized_source
        chunk.metadata["file_name"] = file_name
        chunk.metadata["file_hash"] = file_hash
        chunk.metadata["chunk_index"] = idx
        chunk_ids.append(f"{file_hash[:16]}:{idx}")

    vector_store = get_vector_store()

    # Replace any previous chunks from the same file name or hash to prevent duplicates.
    try:
        vector_store._collection.delete(
            where={
                "$or": [
                    {"file_name": file_name},
                    {"source": normalized_source},
                    {"file_hash": file_hash},
                ]
            }
        )
    except Exception:
        pass

    vector_store.add_documents(chunks, ids=chunk_ids)

    register_document(
        file_name=file_name,
        page_count=len(documents),
        chunk_count=len(chunks),
        file_hash=file_hash,
    )

    print(f"[Ingestion] Indexed '{file_name}': {len(documents)} pages, {len(chunks)} chunks.")

    return {
        "file_name": file_name,
        "status": "indexed",
        "pages": len(documents),
        "chunks": len(chunks),
    }


def delete_document(file_name: str) -> None:
    """Remove a document's chunks from ChromaDB, delete its raw file if present, and update registry."""
    collection = _get_collection()
    normalized_source = f"data/raw/{file_name}"

    collection.delete(
        where={
            "$or": [
                {"file_name": file_name},
                {"source": normalized_source},
            ]
        }
    )

    raw_path = os.path.join("data", "raw", file_name)
    if os.path.exists(raw_path):
        try:
            os.remove(raw_path)
        except OSError:
            pass

    unregister_document(file_name)
    print(f"[Ingestion] Deleted '{file_name}' from ChromaDB and document registry.")


def get_indexed_documents() -> list[dict]:
    """Return a summary of all documents currently indexed in ChromaDB."""
    return get_registered_documents()


if __name__ == "__main__":

    create_vector_store()
