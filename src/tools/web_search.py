import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

load_dotenv()


def get_tavily_client():
    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing from .env")

    return TavilyClient(api_key=api_key)


def search_web(query: str, max_results: int = 5):
    """
    Search the web and return relevant results with source URLs.
    """
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    client = get_tavily_client()

    response = client.search(
        query=query,
        max_results=max_results,
        search_depth="basic",
        include_answer=False,
        include_raw_content=True
    )

    results = []

    for item in response.get("results", []):
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "raw_content": item.get("raw_content", ""),
            "score": item.get("score", 0)
        })

    return results


@tool("tavily_web_search")
def tavily_web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web using Tavily for up-to-date information and source URLs."""
    return search_web(query=query, max_results=max_results)
