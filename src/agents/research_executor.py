from src.tools.web_search import search_web


def execute_research_tasks(
    research_tasks: list,
    max_results: int = 5,
) -> list[dict]:
    """
    Execute research tasks sequentially using Tavily.
    Each task is searched independently.
    Results are stored with their corresponding task metadata.
    """
    completed_tasks = []

    for task in research_tasks:
        if isinstance(task, dict):
            task_id = task.get("task_id")
            query = task.get("query", "")
            objective = task.get("objective", "")
        else:
            task_id = task.task_id
            query = task.query
            objective = task.objective

        print(f"\n[Research Executor] Executing Task {task_id}")
        print(f"[Research Executor] Query: {query}")

        try:
            results = search_web(
                query=query,
                max_results=max_results,
            )

            task_result = {
                "task_id": task_id,
                "query": query,
                "objective": objective,
                "status": "completed",
                "error": None,
                "results": results,
            }
            print(f"[Research Executor] Task {task_id} completed ({len(results)} results).")
        except Exception as error:
            print(f"[Research Executor] Task {task_id} failed: {error}")
            task_result = {
                "task_id": task_id,
                "query": query,
                "objective": objective,
                "status": "failed",
                "error": str(error),
                "results": [],
            }

        completed_tasks.append(task_result)

    return completed_tasks
