
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="🔍",
    layout="wide"
)

from src.auth import authenticated_user_id, is_authenticated
if not is_authenticated(st.user):
    st.title("ResearchPilot")
    st.write("Sign in to access your private research workspace.")
    try:
        oidc_configured = bool(st.secrets.get("auth", {}).get("server_metadata_url"))
    except Exception:
        oidc_configured = False
    if oidc_configured:
        st.button("Sign in", on_click=st.login, type="primary")
    else:
        st.error("Authentication is not configured, so ResearchPilot cannot open a user workspace.")
        st.markdown(
            "Add the Streamlit OIDC `[auth]` settings from the README to "
            "`.streamlit/secrets.toml` for local use or to Streamlit Community "
            "Cloud Secrets for deployment, then restart the app."
        )
    st.stop()
USER_ID = authenticated_user_id(st.user)
if st.session_state.get("_identity_user_id") != USER_ID:
    st.session_state.clear()
    st.session_state["_identity_user_id"] = USER_ID


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

.hero {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(135deg, #172554, #1e293b);
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

section[data-testid="stSidebar"] div.stButton > button {
    justify-content: flex-start;
    text-align: left;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATABASE AND GRAPH INITIALIZATION
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_research_resources():

    print("[Startup] Initializing ResearchPilot...")

    from src.database.connection import get_checkpointer
    from src.graphs.research_graph import build_research_graph

    checkpointer, pool = get_checkpointer()

    graph = build_research_graph(checkpointer)

    print("[Startup] ResearchPilot ready.")

    return graph, pool


graph, db_pool = get_research_resources()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_thread_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def get_message_text(message):

    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    return str(content)


def get_thread_snapshot(thread_id):

    cached_snapshots = st.session_state.setdefault("thread_snapshots", {})

    if thread_id in cached_snapshots:
        return cached_snapshots[thread_id]

    # A fresh chat has a server-generated ID but is not persisted until its
    # first prompt is submitted.
    if thread_id not in st.session_state.get("saved_threads", []):
        cached_snapshots[thread_id] = None
        return None

    ensure_thread_owner(thread_id)

    config = get_thread_config(thread_id)
    snapshot = graph.get_state(config)
    cached_snapshots[thread_id] = snapshot

    return snapshot


def get_conversation_history(thread_id):

    snapshot = get_thread_snapshot(thread_id)

    if not snapshot or not snapshot.values:
        return []

    return snapshot.values.get("messages", [])


def ensure_thread_owner(thread_id):
    from src.database.thread_ownership import ensure_thread_owner as verify_owner
    verify_owner(db_pool, thread_id, USER_ID)


def get_saved_threads():

    """
    Discover conversations persisted in LangGraph's
    PostgreSQL checkpoints table, ordered by most recent activity.
    """

    if "saved_threads" in st.session_state:
        return list(st.session_state.saved_threads)

    try:

        with db_pool.connection() as connection:
            rows = connection.execute("""
                SELECT rt.thread_id FROM public.researchpilot_threads AS rt
                WHERE rt.user_id = %s
                  AND EXISTS (
                      SELECT 1 FROM public.checkpoints AS cp
                      WHERE cp.thread_id = rt.thread_id
                  )
                ORDER BY rt.created_at DESC
                LIMIT 20
            """, (USER_ID,)).fetchall()

        threads = [
            row["thread_id"] if isinstance(row, dict) else row[0]
            for row in rows
        ]
        st.session_state.saved_threads = threads
        return list(threads)

    except Exception as error:

        print("[Database] Could not load conversations:", error)

        return []


def _extract_title_from_snapshot(snapshot) -> str:
    if snapshot and snapshot.values:
        for message in snapshot.values.get("messages", []):
            if isinstance(message, HumanMessage):
                title = get_message_text(message).strip()
                if title:
                    return title[:38] + ("..." if len(title) > 38 else "")
    return "New Chat"


def preload_thread_titles(thread_ids: list[str]) -> None:
    cached_titles = st.session_state.setdefault("thread_titles", {})
    missing = [tid for tid in thread_ids if tid not in cached_titles]
    if not missing:
        return

    cached_snapshots = st.session_state.setdefault("thread_snapshots", {})

    def _fetch(tid: str):
        snap = graph.get_state(get_thread_config(tid))
        return tid, snap, _extract_title_from_snapshot(snap)

    with ThreadPoolExecutor(max_workers=min(5, len(missing))) as executor:
        for tid, snap, title in executor.map(_fetch, missing):
            cached_snapshots[tid] = snap
            cached_titles[tid] = title



def get_thread_title(thread_id):

    cached_titles = st.session_state.setdefault("thread_titles", {})

    if thread_id in cached_titles:
        return cached_titles[thread_id]

    snapshot = get_thread_snapshot(thread_id)
    formatted = _extract_title_from_snapshot(snapshot)
    cached_titles[thread_id] = formatted
    return formatted


def create_new_chat():
    st.session_state.active_thread_id = str(uuid4())


def register_new_thread(thread_id):
    with db_pool.connection() as connection:
        connection.execute(
            "INSERT INTO public.researchpilot_threads(thread_id, user_id) "
            "VALUES (%s, %s) ON CONFLICT (thread_id) DO NOTHING",
            (thread_id, USER_ID),
        )
    ensure_thread_owner(thread_id)


def select_thread(thread_id):
    saved_threads = st.session_state.get("saved_threads", [])
    if thread_id not in saved_threads and thread_id != st.session_state.get("active_thread_id"):
        raise PermissionError("Conversation access denied.")
    if thread_id in saved_threads:
        ensure_thread_owner(thread_id)
    st.session_state.active_thread_id = thread_id


def delete_chat_thread(thread_id: str):
    ensure_thread_owner(thread_id)
    checkpointer = getattr(graph, "checkpointer", None)
    if checkpointer is not None:
        checkpointer.delete_thread(thread_id)
    with db_pool.connection() as connection:
        connection.execute("DELETE FROM public.researchpilot_threads WHERE thread_id = %s AND user_id = %s", (thread_id, USER_ID))

    if "saved_threads" in st.session_state:
        st.session_state.saved_threads = [
            t for t in st.session_state.saved_threads if t != thread_id
        ]

    st.session_state.get("thread_snapshots", {}).pop(thread_id, None)
    cached_titles = st.session_state.get("thread_titles", {})
    if thread_id in cached_titles:
        cached_titles.pop(thread_id, None)

    if st.session_state.get("active_thread_id") == thread_id:
        st.session_state.active_thread_id = str(uuid4())


@st.dialog("Delete Chat")
def confirm_delete_chat_dialog(thread_id: str, title: str):
    st.write(f"Are you sure you want to delete **{title}**?")
    st.caption("This will permanently remove the conversation history.")

    col_cancel, col_confirm = st.columns(2)
    with col_cancel:
        if st.button("Cancel", key="cancel_delete_chat", use_container_width=True):
            st.rerun()
    with col_confirm:
        if st.button(
            "Delete",
            key="confirm_delete_chat",
            type="primary",
            use_container_width=True,
        ):
            delete_chat_thread(thread_id)
            st.rerun()


def get_cached_indexed_documents():

    if "indexed_docs" in st.session_state:
        return st.session_state.indexed_docs

    try:
        from src.retrieval.vector_store import get_indexed_documents

        docs = get_indexed_documents(USER_ID)
        st.session_state.indexed_docs = docs
        return docs
    except Exception as error:
        print("[Vector Store] Could not list indexed documents:", error)
        return []


def process_uploaded_documents(uploaded_files):

    from src.retrieval.document_registry import (
        compute_bytes_hash,
        find_duplicate_document,
    )
    from src.retrieval.vector_store import ingest_document

    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    indexed = []
    skipped = []
    errors = []
    batch_hashes: dict[str, str] = {}

    for uploaded_file in uploaded_files:
        safe_name = os.path.basename(uploaded_file.name)
        document_id = str(uuid4())
        save_path = os.path.join(raw_dir, USER_ID, document_id, safe_name)

        try:
            file_bytes = bytes(uploaded_file.getbuffer())
            file_hash = compute_bytes_hash(file_bytes)

            if file_hash in batch_hashes:
                skipped.append({
                    "file_name": safe_name,
                    "reason": "duplicate_content",
                    "existing_file": batch_hashes[file_hash],
                })
                continue

            duplicate = find_duplicate_document(USER_ID, safe_name, file_hash)
            if duplicate is not None:
                reason, existing = duplicate
                skipped.append({
                    "file_name": safe_name,
                    "reason": reason,
                    "existing_file": existing["file_name"],
                })
                continue

            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(file_bytes)

            summary = ingest_document(save_path, USER_ID, document_id=document_id)
            if summary.get("status") == "skipped":
                skipped.append(summary)
            else:
                batch_hashes[file_hash] = safe_name
                indexed.append(summary)
        except Exception as error:
            errors.append(f"{safe_name}: {error}")

    if indexed:
        st.session_state.pop("indexed_docs", None)
    return indexed, skipped, errors


def delete_indexed_document(document_id: str):

    from src.retrieval.vector_store import delete_document

    try:
        deleted = delete_document(USER_ID, document_id)
        if not deleted:
            raise PermissionError("Document access denied.")
        if "indexed_docs" in st.session_state:
            st.session_state.indexed_docs = [
                doc for doc in st.session_state.indexed_docs
                if doc.get("document_id") != document_id
            ]
        st.session_state["doc_delete_feedback"] = ("success", "Document deleted.")
    except Exception as error:
        st.session_state["doc_delete_feedback"] = ("error", f"Failed to delete document: {error}")


@st.dialog("Delete document")
def confirm_delete_document(document_id: str, file_name: str):
    st.warning("This will permanently delete the document and its indexed chunks.")
    st.text(file_name)
    cancel, delete = st.columns(2)
    with cancel:
        if st.button("Cancel", key="cancel_delete_document", use_container_width=True):
            st.rerun()
    with delete:
        if st.button("Delete", key="confirm_delete_document", type="primary", use_container_width=True):
            delete_indexed_document(document_id)
            st.rerun()


# --------------------------------------------------
# SESSION INITIALIZATION
# --------------------------------------------------

if "active_thread_id" not in st.session_state:

    st.session_state.active_thread_id = str(uuid4())


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🔍 ResearchPilot")

    st.caption("AI Research Assistant")

    st.divider()

    st.subheader("📚 Knowledge Base")

    @st.fragment
    def render_knowledge_base():
        uploader_key = st.session_state.setdefault("uploader_key", 0)

        uploaded_files = st.file_uploader(
            "Upload research documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key=f"document_uploader_{uploader_key}"
        )

        st.info("Choose your files, then select **Process & Index** to add them to the Knowledge Base.")

        if uploaded_files:

            if st.button(
                "📥 Process & Index",
                key="process_docs_button",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Processing and indexing documents..."):

                    processed, skipped, errors = process_uploaded_documents(uploaded_files)

                for item in processed:
                    st.session_state[f"select_doc_{item['document_id']}"] = True

                st.session_state["upload_feedback"] = (processed, skipped, errors)
                st.session_state["uploader_key"] = uploader_key + 1
                st.rerun(scope="fragment")

        feedback = st.session_state.pop("upload_feedback", None)
        if feedback:
            processed, skipped, errors = feedback
            if processed:
                summary_lines = [
                    f"{item['file_name']} ({item['pages']} pages, {item['chunks']} chunks)"
                    for item in processed
                ]
                st.success("Indexed: " + ", ".join(summary_lines))

            if skipped:
                skip_lines = [
                    f"{item['file_name']} (already indexed as {item['existing_file']})"
                    if item.get("existing_file") and item["existing_file"] != item["file_name"]
                    else f"{item['file_name']} (already indexed)"
                    for item in skipped
                ]
                st.info("Skipped duplicate(s): " + ", ".join(skip_lines))

            for err in errors:
                st.error(err)

        delete_feedback = st.session_state.pop("doc_delete_feedback", None)
        if delete_feedback:
            level, msg = delete_feedback
            if level == "success":
                st.success(msg)
            else:
                st.error(msg)

        indexed_docs = get_cached_indexed_documents()

        if indexed_docs:

            doc_search = st.text_input(
                "Search documents",
                placeholder="🔍 Search documents by filename...",
                label_visibility="collapsed",
                key="doc_search_query"
            ).strip().lower()

            filtered_docs = [
                doc for doc in indexed_docs
                if not doc_search or doc_search in doc["file_name"].lower()
            ]

            if filtered_docs:
                for doc in filtered_docs:
                    file_name = doc["file_name"]
                    doc_id = doc["document_id"]
                    select_key = f"select_doc_{doc_id}"
                    if select_key not in st.session_state:
                        st.session_state[select_key] = True

                    col_check, col_del = st.columns([0.82, 0.18])
                    with col_check:
                        st.checkbox(
                            file_name,
                            key=select_key
                        )
                        st.caption(
                            f"📅 {doc['upload_date']} · {doc['page_count']}p · {doc['chunk_count']} chunks"
                        )
                    with col_del:
                        if st.button(
                            "🗑️",
                            key=f"delete_doc_{doc_id}",
                            help=f"Delete {file_name}",
                        ):
                            confirm_delete_document(doc_id, file_name)
            else:
                st.caption("No matching documents found.")

            selected_count = sum(
                1 for doc in indexed_docs
                if st.session_state.get(f"select_doc_{doc['document_id']}", True)
            )
            st.caption(f"Searching {selected_count} of {len(indexed_docs)} document(s)")

        else:

            st.caption("No documents indexed yet.")

    render_knowledge_base()

    st.divider()

    st.button(
        "➕ New Chat",
        key="new_chat_button",
        use_container_width=True,
        on_click=create_new_chat
    )

    st.divider()

    st.subheader("Recent Conversations")

    saved_threads = get_saved_threads()

    preload_thread_titles(saved_threads)

    active_thread_id = st.session_state.active_thread_id

    display_threads = list(saved_threads)
    if active_thread_id not in display_threads:
        display_threads.insert(0, active_thread_id)

    for thread_id in display_threads:

        is_active = thread_id == active_thread_id
        is_saved = thread_id in saved_threads
        title = get_thread_title(thread_id)

        if is_saved:
            col_chat, col_del = st.columns([0.82, 0.18])
            with col_chat:
                st.button(
                    f"💬 {title}",
                    key=f"thread_{thread_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    on_click=select_thread,
                    args=(thread_id,)
                )
            with col_del:
                if st.button(
                    "🗑️",
                    key=f"delete_thread_{thread_id}",
                    help=f"Delete {title}",
                ):
                    confirm_delete_chat_dialog(thread_id, title)
        else:
            st.button(
                f"💬 {title}",
                key=f"thread_{thread_id}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                on_click=select_thread,
                args=(thread_id,)
            )

    st.divider()

    st.subheader("Research Engine")

    st.write("🧠 Gemini LLM")
    st.write("🔗 LangGraph")
    st.write("🐘 PostgreSQL Memory")
    st.write("📚 ChromaDB")
    st.write("🔍 Semantic Retrieval")

    st.divider()

    st.caption("ResearchPilot v2.0")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">

    <h1>🔍 ResearchPilot</h1>

    <p>
        Your AI-powered research assistant.
        Ask questions, explore documents and continue
        conversations with persistent AI memory.
    </p>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CURRENT CONVERSATION
# --------------------------------------------------

active_thread_id = st.session_state.active_thread_id

config = get_thread_config(active_thread_id)

st.caption(
    f"Conversation ID: {active_thread_id[:8]}"
)


# --------------------------------------------------
# LOAD AND DISPLAY CHAT HISTORY
# --------------------------------------------------

snapshot = get_thread_snapshot(active_thread_id)
messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []

for message in messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):

            st.markdown(get_message_text(message))

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant"):

            st.markdown(get_message_text(message))


# --------------------------------------------------
# CHAT INPUT AND GRAPH EXECUTION
# --------------------------------------------------

question = st.chat_input(
    "Ask ResearchPilot anything about your documents..."
)


if question:

    with st.chat_message("user"):

        st.markdown(question)

    try:

        with st.chat_message("assistant"):

            selected_documents = [
                doc["document_id"]
                for doc in get_cached_indexed_documents()
                if st.session_state.get(f"select_doc_{doc['document_id']}", True)
            ]

            status_placeholder = st.empty()
            answer_placeholder = st.empty()
            status_placeholder.caption("🔍 Processing...")

            # Persist ownership only when a real prompt is about to be saved.
            if active_thread_id not in st.session_state.get("saved_threads", []):
                register_new_thread(active_thread_id)

            streamed_text = ""
            final_answer = ""

            for mode, data in graph.stream(
                {
                    "question": question.strip(),
                    "messages": [
                        HumanMessage(content=question.strip())
                    ],
                    "retry_count": 0,
                    "max_retries": 1,
                    "selected_documents": selected_documents,
                    "user_id": USER_ID,
                },
                config=config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    msg_chunk, metadata = data
                    if metadata.get("langgraph_node") == "generate":
                        token_text = get_message_text(msg_chunk)
                        if token_text:
                            if not streamed_text:
                                status_placeholder.empty()
                            streamed_text += token_text
                            answer_placeholder.markdown(streamed_text + "▌")
                elif mode == "updates" and isinstance(data, dict):
                    for node_name, node_output in data.items():
                        if not streamed_text:
                            if node_name == "research_planner":
                                status_placeholder.caption("🧭 Planning research tasks...")
                            elif node_name == "research_executor":
                                status_placeholder.caption("🔎 Executing multi-step web research...")
                            elif node_name == "verify_evidence":
                                status_placeholder.caption("✅ Verifying research evidence...")
                            elif node_name == "web_search":
                                status_placeholder.caption("🌐 Searching the web via Tavily...")
                            elif node_name == "retrieve":
                                status_placeholder.caption("✍️ Writing answer...")
                        if isinstance(node_output, dict) and node_output.get("answer"):
                            final_answer = node_output["answer"]

            status_placeholder.empty()
            answer = streamed_text or final_answer

            if answer:
                answer_placeholder.markdown(answer)
            else:
                st.error("No answer was returned.")

        # Invalidate cached snapshot and update title cache immediately.
        st.session_state.get("thread_snapshots", {}).pop(active_thread_id, None)
        cached_titles = st.session_state.setdefault("thread_titles", {})
        if cached_titles.get(active_thread_id, "New Chat") == "New Chat":
            q_text = question.strip()
            cached_titles[active_thread_id] = q_text[:38] + ("..." if len(q_text) > 38 else "")
        st.session_state.pop("saved_threads", None)

        # Rerun to load the authoritative saved graph state.
        st.rerun()

    except Exception as error:

        status_placeholder.empty()

        from src.models import classify_llm_error

        status_code, friendly_msg = classify_llm_error(error)
        if status_code in (429, 503):
            st.warning(friendly_msg)
        else:
            st.error("Research execution failed.")
            st.exception(error)


# --------------------------------------------------
# LATEST RETRIEVAL INFORMATION
# --------------------------------------------------

if snapshot and snapshot.values:

    result = snapshot.values

    sources = result.get("sources", [])
    distance = result.get("best_distance")

    if result.get("answer") and (sources or distance is not None):

        st.divider()

        st.subheader("🔍 Latest Retrieval Information")

        col1, col2, col3 = st.columns(3)

        if result.get("search_source") == "deep_research":
            col1.metric("Search Mode", "🧭 Deep Research")
            col2.metric("Tasks Executed", len(result.get("completed_tasks", [])))
        elif result.get("search_source") == "web":
            col1.metric("Search Mode", "🌐 Web Search")
            col2.metric("Retrieval Attempts", 1)
        else:
            col1.metric(
                "Best Retrieval Distance",
                f"{distance:.4f}" if distance is not None else "N/A"
            )
            col2.metric(
                "Retrieval Attempts",
                result.get("retry_count", 0) + 1
            )

        col3.metric(
            "Sources Retrieved",
            len(sources)
        )

        if result.get("plan"):
            with st.expander("🧭 Research Plan & Tasks"):
                st.write(result["plan"])
                for task in result.get("research_tasks", []):
                    st.caption(
                        f"Task {task.get('task_id')} [{task.get('status', 'done')}]: "
                        f"{task.get('query')}"
                    )

        st.subheader("📚 Retrieved Sources")

        if sources:

            st.dataframe(
                sources,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No source documents were retrieved.")
