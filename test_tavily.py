from src.tools.web_search import search_web

results = search_web(
    "Latest developments in Agentic AI and AI agents",
    max_results=5
)

for index, result in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Title:", result["title"])
    print("URL:", result["url"])
    print("Content:", result["content"][:500])
    print("Relevance:", result["score"])
