
import threading

from langchain_chroma import Chroma

from src.retrieval.embeddings import get_embedding_model

_vector_store_lock = threading.Lock()
_vector_store = None


def get_vector_store():
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    with _vector_store_lock:
        if _vector_store is not None:
            return _vector_store

        print("[Vector Store] Initializing ChromaDB...")

        embedding_model = get_embedding_model()

        vector_store = Chroma(
            collection_name="research_papers",
            embedding_function=embedding_model,
            persist_directory="chroma_db"
        )

        _vector_store = vector_store
        print("[Vector Store] Connected successfully.")

        return _vector_store


def search_documents(query: str, user_id: str, k: int = 3, selected_documents: list[str] | None = None):
    from src.retrieval.document_registry import require_user
    user_id = require_user(user_id)

    if selected_documents is not None and len(selected_documents) == 0:
        return []

    vector_store = get_vector_store()

    search_kwargs = {"query": query, "k": k}
    clauses = [{"user_id": user_id}]
    if selected_documents:
        clauses.append({"document_id": {"$in": selected_documents}})
    search_kwargs["filter"] = clauses[0] if len(clauses) == 1 else {"$and": clauses}

    results = vector_store.similarity_search_with_score(**search_kwargs)

    return results

if __name__ == "__main__":

    query = "How does Retrieval-Augmented Generation work?"

    results = search_documents(query)

    print("\n========== SEMANTIC SEARCH RESULTS ==========\n")

    print("User query:", query)

    for index, (document, score) in enumerate(results, start=1):

        print(f"\n========== RESULT {index} ==========")

        print("\nSimilarity distance:", score)

        print("\nPage:", document.metadata.get("page"))

        print("\nContent:\n")

        print(document.page_content)
