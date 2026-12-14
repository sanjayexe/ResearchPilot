from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.models import invoke_with_resilience, llm


class ResearchTask(BaseModel):
    task_id: int = Field(description="Unique task number")
    query: str = Field(
        description="A specific web search query for this research task"
    )
    objective: str = Field(
        description="What information this task should discover"
    )


class ResearchPlan(BaseModel):
    plan: str = Field(
        description="A short explanation of the overall research strategy"
    )
    research_tasks: list[ResearchTask] = Field(
        description="Independent research tasks required to answer the question",
        min_length=2,
        max_length=5
    )


_planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an autonomous research planner.

Your job is to decompose a complex research question into 2 to 5 independent,
focused web search tasks that together cover every part of the user's question.

Rules:
1. Each task must have a unique sequential task_id starting at 1.
2. Each query must be concise, specific, and optimized for web search.
3. Each objective must clearly state what that task should discover.
4. Ensure tasks do not duplicate each other and collectively cover all aspects
   (e.g., architecture, performance, scalability, use cases, comparisons).
"""
    ),
    (
        "human",
        "Research question:\n{question}"
    ),
])


def create_research_plan(question: str) -> ResearchPlan:
    """
    Convert a complex research question into structured research tasks.
    """
    if not question or not question.strip():
        raise ValueError("Research question cannot be empty.")

    planner = llm.with_structured_output(ResearchPlan)
    chain = _planner_prompt | planner

    plan = invoke_with_resilience(chain, {"question": question.strip()})

    if not plan or not plan.research_tasks:
        raise ValueError("Research planner returned an empty plan.")

    return plan
