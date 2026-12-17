import os
from uuid import uuid4

from src.retrieval.document_registry import (
    _get_collection, compute_file_hash, find_duplicate_document,
    get_registered_documents, register_document, unregister_document, require_user,
)


def ingest_document(file_path: str, user_id: str, document_id: str | None = None) -> dict:
    user_id = require_user(user_id)
    from src.ingestion.pdf_loader import load_document
    from src.ingestion.text_splitter import split_documents
    from src.retrieval.search import get_vector_store

    file_name = os.path.basename(file_path)
    file_hash = compute_file_hash(file_path)
    duplicate = find_duplicate_document(user_id, file_name, file_hash)
    if duplicate:
        reason, existing = duplicate
        return {"file_name": file_name, "status": "skipped", "reason": reason,
                "existing_file": existing["file_name"], "pages": existing.get("page_count", 0),
                "chunks": existing.get("chunk_count", 0)}

    document_id = document_id or str(uuid4())
    documents = load_document(file_path)
    chunks = [c for c in split_documents(documents) if c.page_content and c.page_content.strip()]
    if not chunks:
        raise ValueError(f"No extractable text was found in '{file_name}'.")
    for idx, chunk in enumerate(chunks):
        chunk.metadata.update({"source": file_path, "file_name": file_name,
                               "file_hash": file_hash, "document_id": document_id,
                               "user_id": user_id, "chunk_index": idx})

    get_vector_store().add_documents(chunks, ids=[f"{document_id}:{i}" for i in range(len(chunks))])
    register_document(user_id, document_id, file_name, len(documents), len(chunks), file_hash=file_hash)
    return {"file_name": file_name, "document_id": document_id, "status": "indexed",
            "pages": len(documents), "chunks": len(chunks)}


def delete_document(user_id: str, document_id: str) -> bool:
    user_id = require_user(user_id)
    from src.retrieval.document_registry import get_document
    entry = get_document(user_id, document_id)
    if entry is None:
        return False
    collection = _get_collection()
    collection.delete(where={"$and": [{"user_id": user_id}, {"document_id": document_id}]})
    path = os.path.join("data", "raw", user_id, document_id, entry["file_name"])
    if os.path.exists(path):
        os.remove(path)
    unregister_document(user_id, document_id)
    return True


def get_indexed_documents(user_id: str) -> list[dict]:
    return get_registered_documents(user_id)
