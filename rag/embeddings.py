"""Klient til Ollamas embedding-API: gør tekster til vektorer.

Bruges to steder, og begge steder med samme model, for ellers kan vektorerne ikke sammenlignes:
- ved indeksering (rag/ingest.py), hvor hvert chunk får en vektor
- ved hvert spørgsmål (rag_appliaction/retrieval.py), hvor spørgsmålet får en vektor
"""

import json
import math
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen


DEFAULT_MODEL = "bge-m3"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


def embed_texts(texts: list[str], *, model: str, base_url: str) -> list[list[float]]:
    """Gør hver tekst til en vektor med embeddingmodellen i Ollama.

    Returnerer én vektor pr. tekst, i samme rækkefølge som teksterne.
    """
    if not texts:
        return []

    payload = request_embeddings(texts, model=model, base_url=base_url)
    vectors = payload.get("embeddings") if isinstance(payload, dict) else None
    check_embeddings(vectors, expected_count=len(texts))
    return vectors


def request_embeddings(texts: list[str], *, model: str, base_url: str) -> object:
    """Send teksterne til Ollamas /api/embed, og returnér svaret som Python-data.

    Alle fejl bliver til RuntimeError med en besked, der siger, hvad der gik galt.
    """
    # truncate=False: en tekst, der er for lang til modellen, giver en fejl i stedet for at blive klippet af i stilhed.
    body = {"model": model, "input": texts, "truncate": False}
    request = Request(
        f"{base_url.rstrip('/')}/api/embed",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as error:  # Skal stå før OSError, fordi en HTTPError også er en OSError.
        detail = error.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code} for {model}: {detail}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Could not reach Ollama at {base_url}: {error}") from error
    except ValueError as error:
        raise RuntimeError("Ollama returned an unreadable JSON response.") from error


def check_embeddings(vectors: object, expected_count: int) -> None:
    """Stop med en klar fejl, hvis svaret ikke er én gyldig vektor pr. tekst, alle med samme længde."""
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise RuntimeError("Ollama did not return one embedding per input.")

    dimensions = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Ollama returned an empty or invalid vector.")
        if dimensions is None:
            dimensions = len(vector)  # Den første vektor bestemmer længden, som resten skal have.
        if len(vector) != dimensions or not all(is_number(value) for value in vector):
            raise RuntimeError("Ollama returned vectors with invalid values or dimensions.")


def is_number(value: object) -> bool:
    """Et almindeligt tal: hverken tekst, sand/falsk, NaN eller uendelig."""
    return type(value) in (float, int) and math.isfinite(value)
