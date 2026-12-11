"""Settings for the backend. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field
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
    # Mistral's cloud API, optional and only for comparison with the local model. Empty key = turned off.
    mistral_api_key: str = field(repr=False)  # repr=False: the key never shows up when Settings is printed or logged
    mistral_model: str
    mistral_url: str
    mistral_temperature: float

    @property
    def mistral_enabled(self) -> bool:
        return bool(self.mistral_api_key)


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
        mistral_api_key=env("MISTRAL_API_KEY", "").strip(),
        # Ministral 3 14B, pinned to the December 2025 version so the answers can be reproduced.
        mistral_model=env("MISTRAL_MODEL", "ministral-14b-2512"),
        mistral_url=env("MISTRAL_URL", "https://api.mistral.ai/v1"),
        # Same as LLM_TEMPERATURE for rag-llm, so the two models are compared on equal terms.
        mistral_temperature=float(env("MISTRAL_TEMPERATURE", "0.2")),
    )
