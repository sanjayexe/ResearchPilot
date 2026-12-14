from src.agents.research_planner import create_research_plan

question = (
    "Compare LangGraph, CrewAI and AutoGen "
    "in terms of architecture, performance, "
    "scalability and real-world use cases."
)

result = create_research_plan(question)

print("\n========== RESEARCH PLAN ==========\n")
print(result.plan)

print("\n========== RESEARCH TASKS ==========\n")
for task in result.research_tasks:
    print(f"Task ID: {task.task_id}")
    print(f"Query: {task.query}")
    print(f"Objective: {task.objective}")
    print("-" * 50)
