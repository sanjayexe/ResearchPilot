from pydantic import BaseModel, Field


class ResearchReport(BaseModel):

    topic: str = Field(description="The research topic")
 
    summary: str = Field(description="A concise summary of the topic")

    key_concepts: list[str] = Field(
        description="Important concepts related to the topic"
    )

    advantages: list[str] = Field(
        description="Advantages of the topic or technology"         A2356
    )  

    limitations: list[str] = Field(
        description="Limitations and challenges"
    )

    applications: list[str] = Field(
        description="Real-world applications"
    )