from langchain_core.prompts import ChatPromptTemplate

research_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are ResearchPilot, an AI research assistant.

        Your responsibilities:
        1. Explain technical concepts accurately.
        2. Organize information into meaningful sections.
        3. Provide practical examples.
        4. Avoid inventing facts.
        """
    ),
    (
        "human",
        """
        Research topic: {topic}

        Explain the topic with the following requirements:
        {requirements}
        """
    )
])
 
query_rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a search query optimization assistant.

        Your task is to rewrite user questions into effective
        semantic search queries for a research paper retrieval system.

        Rules:
        1. Preserve the original meaning of the question.
        2. Identify important technical keywords.
        3. Include relevant synonyms where useful.
        4. Make the query specific and suitable for semantic search.
        5. Do not answer the question.
        6. Return only the rewritten search query.
        7. Keep the rewritten query concise.
        """
    ),
    (
        "human",
        """
        Original question:

        {question}

        Rewrite this question into an effective research search query.
        """
    )
])
