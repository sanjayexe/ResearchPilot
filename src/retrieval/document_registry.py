"""User-scoped local document registry. Entries without owners stay quarantined."""
import hashlib
import json
import os
from datetime import datetime

REGISTRY_PATH = os.path.join("data", "processed", "document_registry.json")


def require_user(user_id):
    if not isinstance(user_id, str) or not user_id.strip():
        raise PermissionError("Authenticated user identity is required.")
    return user_id


def compute_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(file_path: str) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _get_collection():
    import chromadb
    import src.retrieval.search as search_module
    if search_module._vector_store is not None:
        return search_module._vector_store._collection
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_or_create_collection(name="research_papers")


def load_registry() -> dict[str, dict]:
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_registry(registry: dict[str, dict]) -> None:
    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def register_document(user_id: str, document_id: str, file_name: str, page_count: int,
                      chunk_count: int, upload_date: str | None = None,
                      file_hash: str | None = None) -> dict:
    user_id = require_user(user_id)
    entry = {"document_id": document_id, "user_id": user_id, "file_name": file_name,
             "upload_date": upload_date or datetime.now().strftime("%Y-%m-%d %H:%M"),
             "page_count": page_count, "chunk_count": chunk_count}
    if file_hash:
        entry["file_hash"] = file_hash
    registry = load_registry()
    registry[document_id] = entry
    save_registry(registry)
    return entry


def find_duplicate_document(user_id: str, file_name: str, file_hash: str):
    user_id = require_user(user_id)
    for entry in load_registry().values():
        if entry.get("user_id") == user_id and entry.get("file_hash") == file_hash:
            return ("already_indexed" if entry.get("file_name") == file_name else "duplicate_content", entry)
    return None


def get_document(user_id: str, document_id: str):
    user_id = require_user(user_id)
    entry = load_registry().get(document_id)
    if not entry or entry.get("user_id") != user_id:
        return None
    return entry


def unregister_document(user_id: str, document_id: str) -> bool:
    if get_document(user_id, document_id) is None:
        return False
    registry = load_registry()
    del registry[document_id]
    save_registry(registry)
    return True


def get_registered_documents(user_id: str) -> list[dict]:
    user_id = require_user(user_id)
    return sorted((e for e in load_registry().values() if e.get("user_id") == user_id),
                  key=lambda item: item.get("upload_date", ""), reverse=True)
