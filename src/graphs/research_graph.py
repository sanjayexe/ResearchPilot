
import os
import re
import math
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)


DISTANCE_THRESHOLD = 1.35


# --------------------------------------------------
# 1. CONVERSATION CONTEXTUALIZATION PROMPT
# --------------------------------------------------

contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a query contextualization assistant.
Your job is to convert the user's latest question into a
standalone question that can be understood without seeing
the previous conversation.

Instructions:
1. Use conversation history to understand references such as
   "it", "they", "that", "its limitations", etc.
2. Preserve the user's original intent.
3. Do not answer the question.
4. Do not add information that was not discussed.
5. If the latest question is already standalone, return it unchanged.
6. Return ONLY the standalone question.
"""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    (
        "human",
        "Latest user question:\n{question}"
    )
])


# --------------------------------------------------
# 2. LANGGRAPH STATE
# --------------------------------------------------

class ResearchState(TypedDict, total=False):

    # Persistent conversation messages
    messages: Annotated[list[AnyMessage], add_messages]

    # Current user question
    question: str

    # Contextualized retrieval query
    search_query: str

    # Research planning
    plan: str
    research_tasks: list[dict]

    # Research execution
    completed_tasks: list[dict]
    current_task_index: int

    # Context and answer
    context: str
    answer: str
    sources: list[dict]

    # Retrieval control
    best_distance: float | None
    retry_count: int
    max_retries: int
    selected_documents: list[str] | None
    user_id: str

    # Search metadata
    search_source: str

# --------------------------------------------------
# 3. HELPER FUNCTIONS & CASUAL CHAT ROUTING
# --------------------------------------------------

_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|hiya|yo+|sup|w+[ae]s+[au]+p+|wh?at'?s\s+up|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|gm|ge|"
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|how'?s\s+it\s+going|how\s+do\s+you\s+do)"
    r"(?:\s+(?:there|bro|man|dude|buddy|friend|everyone|all|today))?$"
)

_THANKS_RE = re.compile(
    r"^(?:thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much|bro|man|dude))?|thank\s+you(?:\s+(?:so\s+much|very\s+much))?|thx|ty)$"
)

_BYE_RE = re.compile(
    r"^(?:bye+|goodbye|see\s+(?:ya|you(?:\s+later)?)|cya|take\s+care|gn)$"
)

_ACK_RE = re.compile(
    r"^(?:ok|okay|k|kk|cool|nice|great|awesome|got\s+it|alright|sounds\s+good)$"
)

_META_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help)$"
)


def _normalize_text(text: str) -> str:
    cleaned = text.strip().lower()
    return re.sub(r"[!?.,~'\"`]+$", "", cleaned).strip()


def is_casual_message(text: str) -> bool:
    normalized = _normalize_text(text)
    if not normalized:
        return True
    return bool(
        _GREETING_RE.match(normalized)
        or _THANKS_RE.match(normalized)
        or _BYE_RE.match(normalized)
        or _ACK_RE.match(normalized)
        or _META_RE.match(normalized)
    )


_WEB_EXPLICIT_RE = re.compile(
    r"\b(?:search\s+(?:the\s+)?web|search\s+online|look\s+up\s+online|web\s+search|tavily|google\s+for)\b",
    re.IGNORECASE,
)

_WEB_FRESH_RE = re.compile(
    r"\b(?:latest|newest|recent|current|currently|today|this\s+week|this\s+month|this\s+year|"
    r"news|trending|2025|2026)\b",
    re.IGNORECASE,
)

_LOCAL_DOC_RE = re.compile(
    r"\b(?:paper|papers|document|documents|doc|docs|pdf|pdfs|uploaded|file|files|page|pages|knowledge\s+base)\b",
    re.IGNORECASE,
)


_DEEP_RESEARCH_RE = re.compile(
    r"\b(?:compare|comparison|contrast|versus|vs\.?|pros\s+and\s+cons|trade-?offs?|"
    r"in\s+terms\s+of|comprehensive|in-?depth|evaluate|benchmark|architecture.*scalability)\b",
    re.IGNORECASE,
)


def _needs_deep_research(text: str) -> bool:
    if _LOCAL_DOC_RE.search(text):
        return False
    return bool(_DEEP_RESEARCH_RE.search(text))


def _needs_web_search_upfront(text: str) -> bool:
    if _WEB_EXPLICIT_RE.search(text):
        return True
    if _WEB_FRESH_RE.search(text) and not _LOCAL_DOC_RE.search(text):
        return True
    return False


def route_initial_intent(state: ResearchState):
    question = state.get("question", "")
    if is_casual_message(question):
        print("\n[Router] Casual message detected. Skipping RAG pipeline.")
        return "casual_chat"
    if _needs_deep_research(question):
        print("\n[Router] Complex research question detected. Routing to Research Planner.")
        return "research_planner"
    if _needs_web_search_upfront(question):
        print("\n[Router] Live/web query detected. Routing to Tavily web search.")
        return "web_search"
    return "contextualize"


def casual_chat_node(state: ResearchState):
    normalized = _normalize_text(state.get("question", ""))

    if _THANKS_RE.match(normalized):
        answer = "You're welcome! Let me know if you have any questions about your research documents."
    elif _BYE_RE.match(normalized):
        answer = "Goodbye! Feel free to come back anytime when you want to explore your research papers."
    elif _ACK_RE.match(normalized):
        answer = "Sounds good! Ask me anything about your uploaded documents whenever you're ready."
    elif _META_RE.match(normalized):
        answer = (
            "I'm **ResearchPilot**, your AI research assistant. "
            "Ask me questions about your indexed research papers, request summaries, "
            "or follow up on previous answers with persistent conversation memory."
        )
    elif "how are" in normalized or "how r u" in normalized or "it going" in normalized or "do you do" in normalized:
        answer = "Doing great, thanks for asking! What would you like to explore in your research documents today?"
    else:
        answer = "Hey! Not much—I'm ResearchPilot, ready to help you with your research papers. What would you like to ask?"

    return {
        "answer": answer,
        "sources": [],
        "best_distance": None,
        "retry_count": 0,
        "messages": [
            AIMessage(content=answer)
        ]
    }


def extract_response_text(response):

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):
        return "\n".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict)
        )

    return str(response.content)


# --------------------------------------------------
# 4. CONTEXTUALIZE NODE
# --------------------------------------------------

_FOLLOWUP_REF_RE = re.compile(
    r"\b(?:it|its|it's|they|them|their|theirs|this|that|these|those|such|"
    r"above|previous|earlier|former|latter|same|more|else|further|another)\b",
    re.IGNORECASE,
)


def _needs_contextualization(question: str, chat_history: list) -> bool:
    if not chat_history:
        return False
    words = question.strip().split()
    if len(words) <= 4:
        return True
    return bool(_FOLLOWUP_REF_RE.search(question))


def contextualize_node(state: ResearchState):

    messages = state.get("messages", [])

    # The last message is the current user question.
    # Everything before it is previous conversation history.
    chat_history = messages[:-1]

    question = state["question"]

    if not _needs_contextualization(question, chat_history):

        print("\n[Node] Standalone question detected. Skipping contextualize LLM call.")

        return {
            "search_query": question
        }

    print("\n[Node] Contextualizing follow-up question...")

    from src.models import LLMTransientError, invoke_with_resilience, resilient_llm

    chain = contextualize_prompt | resilient_llm

    try:
        response = invoke_with_resilience(
            chain,
            {
                "chat_history": chat_history,
                "question": question
            },
        )
        standalone_question = extract_response_text(response).strip()
    except LLMTransientError as error:
        print(f"[Node] Contextualization skipped due to {error.status_code}; using original question.")
        standalone_question = question

    if not standalone_question:
        standalone_question = question

    print("[Node] Original question:", question)
    print("[Node] Standalone query:", standalone_question)

    return {
        "search_query": standalone_question
    }


# --------------------------------------------------
# 5. RETRIEVAL NODE
# --------------------------------------------------

def retrieve_node(state: ResearchState):

    retry_count = state.get("retry_count", 0)

    query = state.get("search_query") or state["question"]

    print(f"\n[Node] Retrieval attempt: {retry_count + 1}")
    print(f"[Node] Search query: {query}")

    from src.chains.rag_chain import format_documents
    from src.retrieval.search import search_documents

    selected_documents = state.get("selected_documents")
    results = search_documents(query, user_id=state["user_id"], k=4, selected_documents=selected_documents)

    if not results:

        return {
            "context": "",
            "sources": [],
            "best_distance": None,
        }

    context = format_documents(results)

    sources = [
        {
            "document": document.metadata.get("file_name") or os.path.basename(
                str(document.metadata.get("source", "Unknown"))
            ),
            "page": (document.metadata.get("page") + 1) if isinstance(document.metadata.get("page"), int) else "N/A",
            "distance": round(float(score), 4) if math.isfinite(float(score)) else None,
        }
        for document, score in results
    ]

    finite_distances = [float(score) for _, score in results if math.isfinite(float(score))]
    best_distance = min(finite_distances) if finite_distances else None

    if best_distance is not None:
        print(f"[Node] Best retrieval distance: {best_distance:.4f}")

    return {
        "context": context,
        "sources": sources,
        "best_distance": best_distance,
        "search_source": "documents",
    }


# --------------------------------------------------
# 6. ROUTER
# --------------------------------------------------

def route_after_retrieval(state: ResearchState):

    best_distance = state.get("best_distance")

    retry_count = state.get("retry_count", 0)

    max_retries = state.get("max_retries", 1)

    if (
        isinstance(best_distance, (int, float))
        and math.isfinite(best_distance)
        and best_distance <= DISTANCE_THRESHOLD
    ):

        print("[Router] Relevant results found.")

        return "generate"

    if retry_count < max_retries:

        print("[Router] Insufficient relevance. Rewriting query.")

        return "retry"

    print("[Router] Retry limit reached. Falling back to Tavily web search.")

    return "web_search"


# --------------------------------------------------
# 7. RETRY NODE
# --------------------------------------------------

def retry_node(state: ResearchState):

    print("\n[Node] Rewriting search query using Gemini...")

    from src.models import LLMTransientError, invoke_with_resilience, resilient_llm
    from src.prompts import query_rewrite_prompt

    chain = query_rewrite_prompt | resilient_llm

    try:
        response = invoke_with_resilience(
            chain,
            {
                "question": state.get("search_query") or state["question"]
            },
        )
        rewritten_query = extract_response_text(response).strip()
    except LLMTransientError as error:
        print(f"[Node] Query rewrite skipped due to {error.status_code}; keeping existing query.")
        rewritten_query = state.get("search_query") or state["question"]

    if not rewritten_query:
        rewritten_query = state["question"]

    print("[Node] Rewritten query:", rewritten_query)

    return {
        "search_query": rewritten_query,
        "retry_count": state.get("retry_count", 0) + 1
    }


# --------------------------------------------------
# 8. GENERATION NODE
# --------------------------------------------------

def generate_node(state: ResearchState):

    print("\n[Node] Generating research answer...")

    messages = state.get("messages", [])

    # Exclude the current user message because the prompt
    # already receives it separately as {question}.
    chat_history = messages[:-1]

    from src.chains.rag_chain import rag_prompt
    from src.models import invoke_with_resilience, resilient_llm

    context = state.get("context", "")
    if state.get("plan") and state.get("search_source") == "deep_research":
        context = f"Research Strategy: {state['plan']}\n\n{context}"

    chain = rag_prompt | resilient_llm

    response = invoke_with_resilience(
        chain,
        {
            "context": context,
            "question": state["question"],
            "chat_history": chat_history,
        },
    )

    answer = extract_response_text(response).strip()

    if not answer:
        raise ValueError("Gemini returned an empty response.")

    print("[Node] Research answer generated successfully.")

    return {
        "answer": answer,
        "messages": [
            AIMessage(content=answer)
        ]
    }


# --------------------------------------------------
# 9. AUTONOMOUS RESEARCH PLANNER, EXECUTOR & VERIFIER
# --------------------------------------------------

def research_planner_node(state: ResearchState):

    question = state["question"]
    print(f"\n[Node] Generating structured research plan for: {question}")

    try:
        from src.agents.research_planner import create_research_plan

        research_plan = create_research_plan(question)
        tasks = [
            {
                "task_id": task.task_id,
                "query": task.query,
                "objective": task.objective,
                "status": "pending",
            }
            for task in research_plan.research_tasks
        ]
        print(f"[Node] Plan created with {len(tasks)} research tasks.")
        return {
            "plan": research_plan.plan,
            "research_tasks": tasks,
            "completed_tasks": [],
            "current_task_index": 0,
            "search_source": "deep_research",
        }
    except Exception as error:
        print(f"[Node] Research planner failed ({error}); falling back to single web search.")
        return {
            "plan": "",
            "research_tasks": [],
            "completed_tasks": [],
            "current_task_index": 0,
            "search_source": "web",
        }


def route_after_planner(state: ResearchState):
    if state.get("research_tasks"):
        return "research_executor"
    return "web_search"


def research_executor_node(state: ResearchState):

    tasks = state.get("research_tasks") or []
    print(f"\n[Node] Executing {len(tasks)} research tasks via Tavily...")

    from src.agents.research_executor import execute_research_tasks

    completed_tasks = execute_research_tasks(
        research_tasks=tasks,
        max_results=4,
    )

    updated_tasks = [
        {
            "task_id": t.get("task_id"),
            "query": t.get("query"),
            "objective": t.get("objective"),
            "status": t.get("status"),
        }
        for t in completed_tasks
    ]

    return {
        "research_tasks": updated_tasks,
        "completed_tasks": completed_tasks,
        "current_task_index": len(completed_tasks),
    }


def verify_evidence_node(state: ResearchState):

    completed_tasks = state.get("completed_tasks") or []
    print(f"\n[Node] Verifying and deduplicating evidence from {len(completed_tasks)} task(s)...")

    from src.agents.evidence_verifier import verify_and_format_evidence

    context, sources = verify_and_format_evidence(completed_tasks)

    print(f"[Node] Verified {len(sources)} unique source(s).")

    return {
        "context": context,
        "sources": sources,
        "best_distance": None,
        "search_source": "deep_research",
    }


def route_after_verification(state: ResearchState):
    if state.get("context"):
        return "generate"
    return "fallback"


# --------------------------------------------------
# 10. WEB SEARCH NODE (TAVILY TOOL)
# --------------------------------------------------

def web_search_node(state: ResearchState):

    query = state.get("search_query") or state["question"]

    print(f"\n[Node] Searching the web via Tavily: {query}")

    try:
        from src.tools.web_search import tavily_web_search

        results = tavily_web_search.invoke({"query": query, "max_results": 5})
    except Exception as error:
        print(f"[Node] Web search failed: {error}")
        return {
            "context": "",
            "sources": [],
            "best_distance": None,
            "search_source": "web",
        }

    if not results:
        return {
            "context": "",
            "sources": [],
            "best_distance": None,
            "search_source": "web",
        }

    context_parts = []
    sources = []

    for item in results:
        title = item.get("title") or "Web Result"
        url = item.get("url", "")
        snippet = (item.get("content") or item.get("raw_content") or "").strip()
        if len(snippet) > 1500:
            snippet = snippet[:1500] + "..."

        context_parts.append(
            f"Source: Web — {title}\nURL: {url}\nContent: {snippet}"
        )
        sources.append({
            "source": title,
            "url": url,
            "score": round(float(item.get("score", 0.0)), 4),
        })

    print(f"[Node] Tavily returned {len(results)} web result(s).")

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "best_distance": None,
        "search_source": "web",
    }


def route_after_web_search(state: ResearchState):
    if state.get("context"):
        return "generate"
    return "fallback"


# --------------------------------------------------
# 10. FALLBACK NODE
# --------------------------------------------------

def fallback_node(state: ResearchState):

    print("\n[Node] Executing fallback...")

    answer = (
        "I couldn't find sufficiently relevant information in your "
        "documents or via web search to answer this question. "
        "Please try rephrasing your question or uploading another document."
    )

    return {
        "answer": answer,
        "messages": [
            AIMessage(content=answer)
        ]
    }


# --------------------------------------------------
# 11. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

def build_research_graph(checkpointer=None):

    workflow = StateGraph(ResearchState)

    workflow.add_node("casual_chat", casual_chat_node)
    workflow.add_node("research_planner", research_planner_node)
    workflow.add_node("research_executor", research_executor_node)
    workflow.add_node("verify_evidence", verify_evidence_node)
    workflow.add_node("contextualize", contextualize_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("retry", retry_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("fallback", fallback_node)

    workflow.add_conditional_edges(
        START,
        route_initial_intent,
        {
            "casual_chat": "casual_chat",
            "research_planner": "research_planner",
            "web_search": "web_search",
            "contextualize": "contextualize",
        }
    )

    workflow.add_edge("casual_chat", END)

    workflow.add_conditional_edges(
        "research_planner",
        route_after_planner,
        {
            "research_executor": "research_executor",
            "web_search": "web_search",
        }
    )

    workflow.add_edge("research_executor", "verify_evidence")

    workflow.add_conditional_edges(
        "verify_evidence",
        route_after_verification,
        {
            "generate": "generate",
            "fallback": "fallback",
        }
    )

    workflow.add_edge("contextualize", "retrieve")

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "generate": "generate",
            "retry": "retry",
            "web_search": "web_search",
        }
    )

    workflow.add_edge("retry", "retrieve")

    workflow.add_conditional_edges(
        "web_search",
        route_after_web_search,
        {
            "generate": "generate",
            "fallback": "fallback",
        }
    )

    workflow.add_edge("generate", END)

    workflow.add_edge("fallback", END)

    return workflow.compile(
        checkpointer=checkpointer
    )


# --------------------------------------------------
# 11. TEST THE GRAPH
# --------------------------------------------------

if __name__ == "__main__":

    from src.database.connection import get_checkpointer

    checkpointer, pool = get_checkpointer()

    try:

        graph = build_research_graph(checkpointer)

        config = {
            "configurable": {
                "thread_id": "researchpilot-memory-test"
            }
        }

        question = "Explain retrieval augmented generation."

        result = graph.invoke(
            {
                "question": question,
                "messages": [
                    HumanMessage(content=question)
                ],
                "retry_count": 0,
                "max_retries": 1
            },
            config=config
        )

        print("\n========== RESEARCHPILOT ==========")

        print("\nQuestion:", question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nConversation messages:")

        for message in result.get("messages", []):
            print(
                f"{message.type}: {message.content}"
            )

        print("\nSources:")

        for source in result.get("sources", []):
            print(
                f"Page: {source['page']} | "
                f"Distance: {source['distance']:.4f}"
            )

    finally:
        pool.close()
