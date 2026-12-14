import hashlib
import json
import os
from datetime import datetime

REGISTRY_PATH = os.path.join("data", "processed", "document_registry.json")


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
    if not os.path.exists(REGISTRY_PATH):
        return {}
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


def register_document(
    file_name: str,
    page_count: int,
    chunk_count: int,
    upload_date: str | None = None,
    file_hash: str | None = None,
) -> dict:
    registry = load_registry()
    entry = {
        "file_name": file_name,
        "upload_date": upload_date or datetime.now().strftime("%Y-%m-%d %H:%M"),
        "page_count": page_count,
        "chunk_count": chunk_count,
    }
    if file_hash:
        entry["file_hash"] = file_hash
    registry[file_name] = entry
    save_registry(registry)
    return entry


def _backfill_hashes(registry: dict[str, dict]) -> bool:
    changed = False
    for name, entry in registry.items():
        if not entry.get("file_hash"):
            raw_path = os.path.join("data", "raw", name)
            if os.path.exists(raw_path):
                entry["file_hash"] = compute_file_hash(raw_path)
                changed = True
    if changed:
        save_registry(registry)
    return changed


def find_duplicate_document(file_name: str, file_hash: str) -> tuple[str, dict] | None:
    """Check if a document with the same content hash is already indexed."""
    if not os.path.exists(REGISTRY_PATH):
        sync_registry_with_chroma()

    registry = load_registry()
    _backfill_hashes(registry)

    for existing_name, entry in registry.items():
        if entry.get("file_hash") == file_hash:
            reason = "already_indexed" if existing_name == file_name else "duplicate_content"
            return reason, entry

    return None


def unregister_document(file_name: str) -> None:
    registry = load_registry()
    if file_name in registry:
        del registry[file_name]
        save_registry(registry)


def sync_registry_with_chroma() -> list[dict]:
    """Reconcile the local document registry with chunks actually stored in ChromaDB."""
    collection = _get_collection()
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    chroma_stats: dict[str, dict] = {}
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        name = meta.get("file_name") or os.path.basename(str(meta.get("source", "Unknown")))
        stats = chroma_stats.setdefault(name, {"chunks": 0, "pages": 0, "file_hash": None})
        stats["chunks"] += 1
        if meta.get("file_hash") and not stats["file_hash"]:
            stats["file_hash"] = meta.get("file_hash")

        total_pages = meta.get("total_pages")
        page = meta.get("page")
        if isinstance(total_pages, int):
            stats["pages"] = max(stats["pages"], total_pages)
        elif isinstance(page, int):
            stats["pages"] = max(stats["pages"], page + 1)

    registry = load_registry()
    changed = False

    # Remove stale registry entries no longer in ChromaDB
    for name in list(registry.keys()):
        if name not in chroma_stats:
            del registry[name]
            changed = True

    # Add/update entries found in ChromaDB
    for name, stats in chroma_stats.items():
        if name not in registry:
            raw_path = os.path.join("data", "raw", name)
            if os.path.exists(raw_path):
                ts = os.path.getmtime(raw_path)
                upload_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
                file_hash = stats["file_hash"] or compute_file_hash(raw_path)
            else:
                upload_date = datetime.now().strftime("%Y-%m-%d %H:%M")
                file_hash = stats["file_hash"]

            entry = {
                "file_name": name,
                "upload_date": upload_date,
                "page_count": max(stats["pages"], 1),
                "chunk_count": stats["chunks"],
            }
            if file_hash:
                entry["file_hash"] = file_hash
            registry[name] = entry
            changed = True
        elif registry[name].get("chunk_count") != stats["chunks"]:
            registry[name]["chunk_count"] = stats["chunks"]
            changed = True

    if _backfill_hashes(registry):
        changed = False  # Already saved inside _backfill_hashes

    if changed:
        save_registry(registry)

    return sorted(
        registry.values(),
        key=lambda item: item.get("upload_date", ""),
        reverse=True,
    )


def get_registered_documents() -> list[dict]:
    """Return indexed documents from the local JSON registry without touching ChromaDB when possible."""
    if os.path.exists(REGISTRY_PATH):
        registry = load_registry()
        return sorted(
            registry.values(),
            key=lambda item: item.get("upload_date", ""),
            reverse=True,
        )
    return sync_registry_with_chroma()
