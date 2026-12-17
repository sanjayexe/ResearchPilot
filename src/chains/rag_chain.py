
import os

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from src.models import invoke_with_resilience, resilient_llm
from src.retrieval.search import search_documents


rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are ResearchPilot, an AI research assistant.

Answer the user's question using the provided document context
and relevant conversation history.

Instructions:
1. Prioritize the uploaded document context for factual answers.
2. Use conversation history to understand follow-up questions.
3. Do not invent facts or unsupported information.
4. If the document context does not contain the answer,
   clearly explain that.
5. Organize answers using headings or bullet points when useful.
6. Cite supporting documents using [Document, Page X] or web sources using [Title](URL).
7. Never repeat sentences or paragraphs.
8. Keep answers clear, complete and relevant.
"""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    (
        "human",
        """
Document Context:
{context}

Current User Question:
{question}

Provide a clear and structured answer.
"""
    )
])


def format_documents(results):
    context_parts = []

    for document, score in results:
        source_name = document.metadata.get("file_name") or os.path.basename(
            str(document.metadata.get("source", "Unknown"))
        )
        page = document.metadata.get("page")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Page N/A"

        context_parts.append(
            f"Source: {source_name} ({page_label})\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(context_parts)


def run_rag(question: str, user_id: str, chat_history=None):
    results = search_documents(question, user_id=user_id, k=4)

    context = format_documents(results)

    chain = rag_prompt | resilient_llm

    response = invoke_with_resilience(
        chain,
        {
            "context": context,
            "question": question,
            "chat_history": chat_history or []
        },
    )

    return response, results
