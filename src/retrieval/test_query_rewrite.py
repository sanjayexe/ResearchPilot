
from src.models import llm
from src.prompts import query_rewrite_prompt


def rewrite_query(question: str):

    chain = query_rewrite_prompt | llm

    response = chain.invoke({
        "question": question
    })

    if isinstance(response.content, str):
        return response.content

    return "\n".join(
        block["text"]
        for block in response.content
        if block.get("type") == "text"
    )
    


if __name__ == "__main__":

    question = "What are the benefits of RAG?"

    rewritten_query = rewrite_query(question)

    print("\n========== QUERY REWRITING ==========\n")

    print("Original question:")
    print(question)

    print("\nRewritten search query:")
    print(rewritten_query)
