# ResearchPilot

An AI-powered research assistant built with **LangGraph**, **Gemini**, **ChromaDB**, **Tavily**, **PostgreSQL**, and **Streamlit**.  
ResearchPilot combines local document RAG (Retrieval-Augmented Generation), live web search, autonomous multi-step research planning, and persistent conversation memory in an interactive web interface.

---

## Features

- **Autonomous Multi-Step Research Planner & Executor**
  - Decomposes complex, comparative, or multi-aspect questions into 2–5 structured research tasks using Gemini (`src/agents/research_planner.py`).
  - Executes each task sequentially via Tavily (`src/agents/research_executor.py`), deduplicates and verifies evidence by URL and relevance score (`src/agents/evidence_verifier.py`), and synthesizes a cited report.
- **Intelligent Intent Routing (`src/graphs/research_graph.py`)**
  - **Casual Chat:** Instant responses for greetings, acknowledgments, and meta-questions without hitting retrieval or LLMs.
  - **Deep Research:** Multi-task planning, execution, and evidence verification for complex comparative queries.
  - **Live Web Search:** Direct Tavily search for up-to-date external information, plus automatic web fallback when local documents lack sufficient context.
  - **Document RAG:** Semantic retrieval over uploaded documents with automatic query contextualization and retry rewriting.
- **Knowledge Base & Document Management (`app.py`, `src/retrieval/`)**
  - Upload `.pdf`, `.txt`, and `.md` files directly from the Streamlit sidebar.
  - SHA-256 content-hash deduplication and deterministic ChromaDB chunk IDs prevent duplicate indexing (`src/retrieval/document_registry.py`, `src/retrieval/vector_store.py`).
  - Search indexed documents by filename, view upload date / page count / chunk count, select which documents RAG can search, and delete documents from ChromaDB and the registry.
- **Persistent Conversation Memory (`src/database/connection.py`)**
  - Stores LangGraph conversation checkpoints in PostgreSQL (`PostgresSaver`).
  - Sidebar conversation list with instant switching, **New Chat**, and delete confirmation dialog.
- **Resilient LLM Execution (`src/models.py`)**
  - Automatic retries with exponential backoff for transient HTTP `429` / `503` errors, optional **Groq** fallback (`ChatGroq`), live token streaming in Streamlit, and clean UI error reporting.

---

## Workflow Architecture

```mermaid
flowchart TD
    A[User Question] --> B{Intent Router}
    B -->|Casual greeting / small talk| C[Casual Chat]
    B -->|Complex / comparative query| D[Research Planner]
    B -->|Live / explicit web query| H[Tavily Web Search]
    B -->|Document / general question| E[Contextualize Query]

    D --> F[Research Executor]
    F --> G[Evidence Verification]
    G -->|Verified evidence| I[Research Synthesis]
    G -->|No evidence| J[Fallback]

    E --> K[ChromaDB Retrieve]
    K -->|Relevant chunks found| I
    K -->|Low relevance & retries left| L[Rewrite Query] --> K
    K -->|Still insufficient| H
    H -->|Results found| I
    H -->|No results| J
```

---

## Project Structure

```text
ResearchPilot/
├── app.py                          # Streamlit UI (Knowledge Base, chat, streaming, memory)
├── requirements.txt                # Python dependencies
├── .env                            # API keys and database configuration (not committed)
├── .gitignore
├── data/
│   ├── raw/                        # Uploaded / raw PDF, TXT, MD documents
│   └── processed/                  # Document registry & cached chat titles JSON
├── src/
│   ├── agents/
│   │   ├── research_planner.py     # Gemini structured-output research task planner
│   │   ├── research_executor.py    # Multi-task Tavily search executor
│   │   └── evidence_verifier.py    # URL deduplication & relevance filtering
│   ├── chains/
│   │   └── rag_chain.py            # RAG prompt & document context formatter
│   ├── config/
│   │   └── settings.py             # Environment variable loader
│   ├── database/
│   │   └── connection.py           # PostgreSQL connection pool & LangGraph checkpointer
│   ├── graphs/
│   │   └── research_graph.py       # LangGraph state machine & routing
│   ├── ingestion/
│   │   ├── pdf_loader.py           # PDF, TXT, and Markdown loaders
│   │   └── text_splitter.py        # Recursive character chunking (1000 / 200 overlap)
│   ├── retrieval/
│   │   ├── embeddings.py           # HuggingFace all-MiniLM-L6-v2 embeddings
│   │   ├── vector_store.py         # ChromaDB ingestion, deletion, and indexing
│   │   ├── document_registry.py    # JSON registry & SHA-256 deduplication
│   │   └── search.py               # Filtered semantic similarity search
│   ├── tools/
│   │   └── web_search.py           # Tavily client & LangChain @tool wrapper
│   ├── models.py                   # Gemini LLM, Groq fallback, 429/503 resilience
│   ├── prompts.py                  # Research & query-rewrite prompts
│   ├── schemas.py                  # Pydantic output schemas
│   └── main.py                     # CLI structured research demo
├── test_db.py                      # Database connection test
├── test_tavily.py                  # Tavily web search test
├── test_research_planner.py        # Research planner test
└── test_research_executor.py       # Planner + executor integration test
```

---

## Setup & Installation

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Optional fallback when Gemini hits 429/503
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Tavily Web Search
TAVILY_API_KEY=your_tavily_api_key

# PostgreSQL for LangGraph persistent memory
DATABASE_URL=postgresql://researchpilot_user:your_password@localhost:5434/researchpilot
```

### 3. Verify Database & Initial Vector Store
```powershell
python -m src.database.connection
python -m src.retrieval.vector_store
```

---

## Running the Application

```powershell
streamlit run app.py
```

---

## Running Tests

```powershell
python test_tavily.py
python test_research_planner.py
python test_research_executor.py
```
# Multi-user sign-in and legacy data

ResearchPilot requires Streamlit OIDC login. Configure an identity provider in
Streamlit Community Cloud **Secrets** or, for local development, in
`.streamlit/secrets.toml` using Streamlit's `[auth]` settings:

```toml
# Service credentials are top-level. Gemini and Neon are required;
# Tavily is required for web research; Groq is optional.
DATABASE_URL = "YOUR_NEON_CONNECTION_STRING"
GEMINI_API_KEY = "YOUR_GEMINI_KEY"
GEMINI_MODEL = "YOUR_GEMINI_MODEL"
TAVILY_API_KEY = "YOUR_TAVILY_KEY"
GROQ_API_KEY = "YOUR_GROQ_KEY"
GROQ_MODEL = "YOUR_GROQ_MODEL"

[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "A_LONG_RANDOM_SECRET"
client_id = "YOUR_OIDC_CLIENT_ID"
client_secret = "YOUR_OIDC_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

The app reads these values from Streamlit Secrets in Cloud and from environment
variables (including `.env`) during local development. Never commit real values.

The app derives its opaque owner ID from the verified OIDC issuer and subject.
Users must sign in before app resources are shown. Do not accept a user ID from
URL parameters or form fields.

Before first use, run [`migrations/001_researchpilot_threads.sql`](migrations/001_researchpilot_threads.sql)
once in the Neon SQL Editor using a database role permitted to create tables.
If the app uses a different role in `DATABASE_URL`, grant that role `SELECT`,
`INSERT`, and `DELETE` on `public.researchpilot_threads`. Existing checkpoint
rows are deliberately not assigned to anyone and therefore do not appear in
conversation lists. Back up the registry and ChromaDB before any manual legacy
migration. Existing registry entries and Chroma chunks without
`user_id` are quarantined from listing and retrieval. Do not bulk-assign them
to users. If a legacy document must be restored, establish its owner from a
trusted source and re-ingest it under that user's account; this creates new
owner-tagged chunks while leaving old records untouched. Remove old records
only after verifying the migration and taking a backup.
