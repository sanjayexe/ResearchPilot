from src.agents.research_executor import execute_research_tasks
from src.agents.research_planner import create_research_plan

question = (
    "Compare LangGraph, CrewAI and AutoGen "
    "in terms of architecture, performance, "
    "scalability and real-world use cases."
)

# Step 1: Generate research plan
print("\n========== GENERATING RESEARCH PLAN ==========\n")
research_plan = create_research_plan(question)
print(research_plan.plan)

# Step 2: Execute research tasks
print("\n========== EXECUTING RESEARCH TASKS ==========\n")
completed_tasks = execute_research_tasks(
    research_tasks=research_plan.research_tasks,
    max_results=5,
)

# Step 3: Display execution summary
print("\n========== EXECUTION SUMMARY ==========\n")
total_results = 0
for task in completed_tasks:
    result_count = len(task["results"])
    total_results += result_count
    print(f"Task {task['task_id']} [{task['status']}]: {task['query']} -> {result_count} results")
    if task["results"]:
        top = task["results"][0]
        print(f"  Top Result: {top['title']} ({top['url']}) | Score: {top['score']}")

print(f"\nTotal tasks executed: {len(completed_tasks)} | Total search results: {total_results}")
