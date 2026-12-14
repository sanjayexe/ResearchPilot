
from src.models import llm
from src.prompts import research_prompt
from src.schemas import ResearchReport


def main():

    structured_llm = llm.with_structured_output(ResearchReport)

    chain = research_prompt | structured_llm

    response = chain.invoke({
        "topic": "Retrieval-Augmented Generation",
        "requirements": """
        - Explain RAG architecture.
        - Explain embeddings and vector databases.
        - Give real-world applications.
        - Explain advantages and limitations.
        """
    })

    print("\n========== RESEARCHPILOT ==========\n")

    print(response)

    print("\n========== RESPONSE TYPE ==========\n")
    print(type(response))

    print("\n========== JSON OUTPUT ==========\n")
    print(response.model_dump_json(indent=4))


if __name__ == "__main__":
    main()
