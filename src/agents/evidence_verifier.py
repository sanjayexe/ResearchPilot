from urllib.parse import urlparse


def verify_and_format_evidence(
    completed_tasks: list[dict],
    min_score: float = 0.35,
    max_results_per_task: int = 3,
    max_snippet_chars: int = 1200,
) -> tuple[str, list[dict]]:
    """
    Verify, deduplicate, and format multi-task web search evidence.

    - Filters out empty snippets and low-relevance hits (with per-task fallback
      so valid tasks are not dropped if all scores are borderline).
    - Deduplicates results by normalized URL while preserving task attribution.
    - Returns (formatted_context, sources_list).
    """
    seen_urls: set[str] = set()
    context_sections: list[str] = []
    sources: list[dict] = []

    for task in completed_tasks:
        if task.get("status") != "completed":
            continue

        task_id = task.get("task_id")
        objective = task.get("objective") or task.get("query", "")
        raw_results = task.get("results") or []

        # Filter to items with content and acceptable relevance score
        valid_items = [
            item for item in raw_results
            if (item.get("content") or item.get("raw_content") or "").strip()
            and float(item.get("score", 0.0)) >= min_score
        ]

        # Fallback to top non-empty items if threshold filtered everything out
        if not valid_items:
            valid_items = [
                item for item in raw_results
                if (item.get("content") or item.get("raw_content") or "").strip()
            ][:2]

        valid_items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

        task_lines = [f"### Task {task_id}: {objective}"]
        kept_for_task = 0

        for item in valid_items:
            if kept_for_task >= max_results_per_task:
                break

            url = (item.get("url") or "").strip()
            parsed = urlparse(url)
            norm_url = f"{parsed.netloc.lower()}{parsed.path.rstrip('/')}" if url else ""

            if norm_url and norm_url in seen_urls:
                continue
            if norm_url:
                seen_urls.add(norm_url)

            title = (item.get("title") or url or "Web Source").strip()
            score = round(float(item.get("score", 0.0)), 4)
            snippet = (item.get("content") or item.get("raw_content") or "").strip()
            if len(snippet) > max_snippet_chars:
                snippet = snippet[:max_snippet_chars] + "..."

            task_lines.append(
                f"Source: {title}\nURL: {url}\nRelevance: {score}\nContent: {snippet}"
            )
            sources.append({
                "task": f"Task {task_id}",
                "source": title,
                "url": url,
                "score": score,
            })
            kept_for_task += 1

        if kept_for_task > 0:
            context_sections.append("\n\n".join(task_lines))

    return "\n\n---\n\n".join(context_sections), sources
