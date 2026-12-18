import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.retrieval import document_registry as registry
from src.retrieval import search
from src.retrieval import vector_store
from src.database.thread_ownership import ensure_thread_owner
from src.auth import authenticated_user_id, is_authenticated
from src.graphs.research_graph import retrieve_node, route_after_retrieval


class FakeVectorStore:
    def __init__(self, docs):
        self.docs = docs
        self.kwargs = None

    def similarity_search_with_score(self, **kwargs):
        self.kwargs = kwargs
        filt = kwargs["filter"]
        clauses = filt.get("$and", [filt])
        owner = next(c["user_id"] for c in clauses if "user_id" in c)
        selected_clause = next((c for c in clauses if "document_id" in c), None)
        selected = selected_clause["document_id"]["$in"] if selected_clause else None
        return [(doc, 0.1) for doc in self.docs
                if doc.metadata.get("user_id") == owner
                and (selected is None or doc.metadata.get("document_id") in selected)][:kwargs["k"]]


class UserIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.registry_path = Path(self.temp.name) / "registry.json"
        self.registry_patch = patch.object(registry, "REGISTRY_PATH", str(self.registry_path))
        self.registry_patch.start()

    def tearDown(self):
        self.registry_patch.stop()
        self.temp.cleanup()

    def test_registry_lists_and_denies_cross_owner_document_access(self):
        registry.register_document("user-a", "doc-a", "paper.pdf", 1, 1, file_hash="same")
        registry.register_document("user-b", "doc-b", "paper.pdf", 1, 1, file_hash="same")
        self.assertEqual([d["document_id"] for d in registry.get_registered_documents("user-a")], ["doc-a"])
        self.assertEqual([d["document_id"] for d in registry.get_registered_documents("user-b")], ["doc-b"])
        self.assertIsNone(registry.get_document("user-b", "doc-a"))
        with self.assertRaises(PermissionError):
            registry.get_registered_documents("")

    def test_retrieval_filters_owner_and_selected_document(self):
        from langchain_core.documents import Document
        store = FakeVectorStore([
            Document(page_content="A secret", metadata={"user_id": "user-a", "document_id": "a"}),
            Document(page_content="B secret", metadata={"user_id": "user-b", "document_id": "b"}),
        ])
        with patch.object(search, "get_vector_store", return_value=store):
            results = search.search_documents("secret", user_id="user-a", selected_documents=["a"])
        self.assertEqual([d.page_content for d, _ in results], ["A secret"])
        self.assertEqual(store.kwargs["filter"], {"$and": [
            {"user_id": "user-a"}, {"document_id": {"$in": ["a"]}}
        ]})

    def test_same_filename_uploads_get_distinct_owned_chunk_ids(self):
        from langchain_core.documents import Document

        class InMemoryStore:
            def __init__(self):
                self.items = []

            def add_documents(self, docs, ids):
                self.items.extend(zip(ids, docs))

        store = InMemoryStore()
        with tempfile.TemporaryDirectory() as upload_dir:
            paths = []
            for owner, text in (("user-a", "A text"), ("user-b", "B text")):
                path = Path(upload_dir) / owner / "paper.pdf"
                path.parent.mkdir()
                path.write_text(text, encoding="utf-8")
                paths.append((owner, path))
            with patch("src.ingestion.pdf_loader.load_document", side_effect=lambda p: [Document(page_content=Path(p).read_text(), metadata={"page": 0})]), \
                 patch("src.ingestion.text_splitter.split_documents", side_effect=lambda docs: docs), \
                 patch("src.retrieval.search.get_vector_store", return_value=store):
                for owner, path in paths:
                    self.assertEqual(vector_store.ingest_document(str(path), owner)["status"], "indexed")
        self.assertEqual(len({doc.metadata["document_id"] for _, doc in store.items}), 2)
        self.assertEqual({doc.metadata["user_id"] for _, doc in store.items}, {"user-a", "user-b"})

    def test_unowned_legacy_entries_and_missing_identity_are_excluded(self):
        self.registry_path.write_text(json.dumps({"legacy": {"file_name": "old.pdf"}}), encoding="utf-8")
        self.assertEqual(registry.get_registered_documents("user-a"), [])
        with self.assertRaises(PermissionError):
            search.search_documents("anything", user_id=None)

    def test_other_user_cannot_delete_document_by_identifier(self):
        registry.register_document("user-a", "doc-a", "paper.pdf", 1, 1)
        with patch.object(vector_store, "_get_collection") as get_collection:
            self.assertFalse(vector_store.delete_document("user-b", "doc-a"))
            get_collection.assert_not_called()

    def test_conversation_owner_is_required_to_load_or_resume_thread(self):
        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, query, params=None):
                return self

            def fetchone(self):
                return {"user_id": "user-a"}

        class Pool:
            def connection(self):
                return Connection()

        ensure_thread_owner(Pool(), "thread-a", "user-a")
        with self.assertRaises(PermissionError):
            ensure_thread_owner(Pool(), "thread-a", "user-b")

    def test_missing_streamlit_login_claim_fails_closed_without_attribute_error(self):
        class UserWithoutAuth:
            def __getitem__(self, key):
                raise KeyError(key)

        user = UserWithoutAuth()
        self.assertFalse(is_authenticated(user))
        with self.assertRaises(PermissionError):
            authenticated_user_id(user)

    def test_empty_retrieval_state_is_json_safe_and_retries(self):
        import json
        state = {"question": "Explain this", "user_id": "user-a", "retry_count": 0}
        with patch("src.retrieval.search.search_documents", return_value=[]):
            update = retrieve_node(state)
        self.assertIsNone(update["best_distance"])
        json.dumps(update, allow_nan=False)
        self.assertEqual(route_after_retrieval({**state, **update, "max_retries": 1}), "retry")


if __name__ == "__main__":
    unittest.main()
