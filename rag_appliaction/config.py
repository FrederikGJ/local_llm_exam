"""Indstillingerne for backenden. Hver værdi kan ændres med en miljøvariabel, uden at koden skal røres."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from rag.embeddings import DEFAULT_OLLAMA_URL
from rag.ingest import DEFAULT_DATABASE


@dataclass(frozen=True)
class Settings:
    ollama_url: str  # Hvor Ollama kører. Bruges både til embedding og til den lokale sprogmodel.
    llm_model: str  # Den lokale sprogmodel i Ollama. rag-llm er et alias, som ollama/init-model.sh opretter.
    database: Path  # SQLite-filen med indekset, som rag/ingest.py bygger.
    top_k: int  # Højst så mange chunks kan blive til kilder for ét spørgsmål.
    # Et chunk er relevant, når dets cosine-score ligger mindst så meget over medianen af scoren
    # for alle chunks på samme spørgsmål. README.md beskriver, hvordan værdien er valgt.
    min_margin: float
    # Når intet er relevant: en bedste score under denne grænse betyder, at spørgsmålet er uden for emnet.
    scope_min_score: float
    max_answer_tokens: int  # Loft over svarets længde. Det samme for den lokale model og Mistral.
    cors_origins: list[str]  # De websider, der må kalde API'et fra en browser. * betyder alle.
    # Mistrals API i skyen. Det er valgfrit og kun til sammenligning med den lokale model. Tom nøgle = slået fra.
    mistral_api_key: str = field(repr=False)  # repr=False: nøglen kommer aldrig med, når Settings printes eller logges.
    mistral_model: str
    mistral_url: str
    mistral_temperature: float

    @property
    def mistral_enabled(self) -> bool:
        """Mistral kan kun vælges, når backenden har fået en nøgle."""
        return bool(self.mistral_api_key)


def load_settings() -> Settings:
    """Læs indstillingerne fra miljøvariablerne. Er en variabel ikke sat, bruges standardværdien her."""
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
        # Ministral 3 14B, låst til versionen fra december 2025, så svarene kan genskabes.
        mistral_model=env("MISTRAL_MODEL", "ministral-14b-2512"),
        mistral_url=env("MISTRAL_URL", "https://api.mistral.ai/v1"),
        # Samme værdi som LLM_TEMPERATURE for rag-llm, så de to modeller sammenlignes på lige vilkår.
        mistral_temperature=float(env("MISTRAL_TEMPERATURE", "0.2")),
    )
