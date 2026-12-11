"""The JSON contract between the backend and the frontend. FastAPI also shows it at /docs."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Status = Literal["answered", "no_match", "out_of_scope"]
LlmChoice = Literal["local", "mistral"]


class AnswerRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    use_rag: bool = Field(True, description="False skips retrieval: the LLM answers from its own knowledge only.")
    llm: LlmChoice = Field(
        "local",
        description="local: the local LLM in Ollama. mistral: Mistral's cloud API, for comparison only. "
        "Retrieval, sources and prompt are the same. Needs MISTRAL_API_KEY on the backend.",
    )

    model_config = {
        "json_schema_extra": {"examples": [{"question": "How do I register for a CPR number when I move to Denmark?"}]}
    }


class Source(BaseModel):
    id: int = Field(description="Number used in the answer's citations, e.g. [1].")
    title: str = Field(description="Title of the source document.")
    location: str = Field(description="Readable location in the document, e.g. 'Page 4'.")
    page: int | None = Field(description="Page in the original PDF, when the source is a PDF.")
    section: str | None = Field(
        description="Section heading, when a source text is split by [SECTION ...] markers instead of pages. "
        "Null for the PDF guides in the library."
    )
    url: str | None = Field(description="Link to the source, to the page when possible. Null when the source has no link.")
    score: float = Field(description="Cosine similarity between the question and the best matching passage (0-1).")
    text: str = Field(description="The passage(s) the model was given from this source.")


class Retrieval(BaseModel):
    top_score: float = Field(description="Cosine similarity of the best matching passage.")
    median_score: float = Field(description="Median similarity over all passages: the baseline for this question.")


class AnswerResponse(BaseModel):
    status: Status = Field(
        description="answered: answer built from the sources. no_match: on topic, but the sources do not "
        "answer it. out_of_scope: not about moving to or living in Denmark."
    )
    answer: str = Field(description="The answer with citations like [1], or a fixed reply when not answered.")
    sources: list[Source] = Field(description="The sources the answer is based on. Empty unless status is answered.")
    retrieval: Retrieval | None = Field(description="Retrieval scores. Null when use_rag is false.")
    llm_model: str | None = Field(
        description="The model that was asked, e.g. rag-llm or ministral-14b-2512. "
        "Null when no LLM was called (stopped at retrieval)."
    )


class IndexInfo(BaseModel):
    chunks: int
    documents: int
    embedding_model: str


class HealthResponse(BaseModel):
    ok: bool = Field(description="True when the index is loaded and Ollama has both models. Mistral is not checked.")
    llm_model: str = Field(description="The local chat model in Ollama.")
    mistral_model: str | None = Field(
        description="The model used when llm is mistral. Null when MISTRAL_API_KEY is not set."
    )
    index: IndexInfo | None
    problems: list[str] = Field(description="What is missing when ok is false.")
