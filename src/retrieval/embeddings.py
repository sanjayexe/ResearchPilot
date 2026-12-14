
import threading

from langchain_huggingface import HuggingFaceEmbeddings

_embeddings_lock = threading.Lock()
_embedding_model = None


def get_embedding_model():
    global _embedding_model

    if _embedding_model is not None:
        return _embedding_model

    with _embeddings_lock:
        if _embedding_model is not None:
            return _embedding_model

        print("[Embeddings] Loading embedding model...")

        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu", "local_files_only": True},
                encode_kwargs={"normalize_embeddings": True}
            )
        except Exception:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )

        _embedding_model = embeddings
        print("[Embeddings] Model loaded successfully.")

        return _embedding_model




if __name__ == "__main__":

    embedding_model = get_embedding_model()

    text = "Retrieval Augmented Generation combines retrieval with LLMs."

    vector = embedding_model.embed_query(text)

    print("\n========== EMBEDDING RESULTS ==========\n")

    print("Original text:", text)

    print("Vector dimensions:", len(vector))

    print("First 10 vector values:", vector[:10])
