"""Settings for the backend. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass
from pathlib import Path

from rag.embeddings import DEFAULT_OLLAMA_URL
from rag.ingest import DEFAULT_DATABASE


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    llm_model: str
    database: Path
    top_k: int
    # A chunk counts as relevant when its cosine score beats the median score of all chunks
    # for the same question by at least this margin. See README.md for how it was chosen.
    min_margin: float
    # When nothing is relevant, a top score below this means the question is out of scope.
    scope_min_score: float
    max_answer_tokens: int
    cors_origins: list[str]


def load_settings() -> Settings:
    env = os.environ.get
    return Settings(
        ollama_url=env("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        llm_model=env("RAG_LLM_MODEL", "rag-llm"),
        database=Path(env("RAG_DB", str(DEFAULT_DATABASE))),
        top_k=int(env("RAG_TOP_K", "4")),
        min_margin=float(env("RAG_MIN_MARGIN", "0.17")),
        scope_min_score=float(env("RAG_SCOPE_MIN_SCORE", "0.55")),
        max_answer_tokens=int(env("RAG_MAX_ANSWER_TOKENS", "400")),
        cors_origins=[origin.strip() for origin in env("RAG_CORS_ORIGINS", "*").split(",") if origin.strip()],
    )
