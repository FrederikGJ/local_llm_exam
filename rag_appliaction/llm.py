"""Klienter til de to sprogmodeller: den lokale i Ollama og, valgfrit, Mistrals API i skyen til sammenligning.

Kun selve chat-kaldet er forskelligt for de to. Retrieval, embeddings (bge-m3 i Ollama) og prompten er de samme.

chat() vælger modellen. chat_ollama() og chat_mistral() bygger hver sin forespørgsel og finder
teksten i hver sit svar. Det, de har til fælles, står nederst: beskederne, HTTP-kaldet og fejlene.
"""

import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import Settings
from .schemas import LlmChoice

# Fejl fra Mistral, som man selv kan gøre noget ved, får en besked, der siger hvad.
MISTRAL_ERRORS = {
    401: "Mistral rejected the API key (HTTP 401). Check MISTRAL_API_KEY.",
    429: "Mistral rate limit reached (HTTP 429). Wait a moment and try again.",
}


def chat(system: str, user: str, *, llm: LlmChoice, settings: Settings) -> tuple[str, str]:
    """Spørg den valgte sprogmodel. Returnerer svaret og navnet på den model, der skrev det."""
    if llm == "mistral":
        if not settings.mistral_enabled:
            raise RuntimeError("Mistral is not configured: set MISTRAL_API_KEY on the backend.")
        reply = chat_mistral(
            system, user,
            model=settings.mistral_model, base_url=settings.mistral_url, api_key=settings.mistral_api_key,
            max_tokens=settings.max_answer_tokens, temperature=settings.mistral_temperature,
        )
        return reply, settings.mistral_model

    reply = chat_ollama(
        system, user, model=settings.llm_model, base_url=settings.ollama_url, max_tokens=settings.max_answer_tokens,
    )
    return reply, settings.llm_model


def chat_ollama(system: str, user: str, *, model: str, base_url: str, max_tokens: int) -> str:
    """Spørg den lokale model i Ollama, og returnér dens svar som tekst.

    Temperatur og kontekstvindue sættes ikke her. De er gemt i selve modellen rag-llm (ollama/init-model.sh).
    """
    body = {
        "model": model,
        "messages": chat_messages(system, user),
        "stream": False,  # Hele svaret kommer på én gang i stedet for ord for ord.
        # Tænkende modeller (fx qwen3.5) tænker som standard og kan bruge hele token-budgettet på det,
        # så svaret bliver tomt. Modeller uden tænkning ignorerer indstillingen.
        "think": False,
        # Loft over svarets længde, så en lille model, der begynder at gentage sig selv, bliver stoppet i tide.
        "options": {"num_predict": max_tokens},
    }
    payload = post_json(base_url, "/api/chat", body, service="Ollama", model=model, timeout=300)
    content = payload.get("message", {}).get("content") if isinstance(payload, dict) else None
    return reply_text(content, service="Ollama")


def chat_mistral(
    system: str, user: str, *, model: str, base_url: str, api_key: str, max_tokens: int, temperature: float,
) -> str:
    """Spørg Mistrals API i skyen, og returnér svaret som tekst. Bruges kun til sammenligning med den lokale model.

    Ministral er ikke en tænkende model, så svaret er ren tekst ligesom Ollamas med think=False.
    """
    body = {
        "model": model,
        "messages": chat_messages(system, user),
        "max_tokens": max_tokens,  # Samme loft som num_predict hos Ollama.
        "temperature": temperature,
    }
    payload = post_json(
        base_url, "/chat/completions", body, service="Mistral", model=model, timeout=60,
        extra_headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
        known_errors=MISTRAL_ERRORS,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    return reply_text(content, service="Mistral")


# ---------- Fælles for de to klienter ----------


def chat_messages(system: str, user: str) -> list[dict[str, str]]:
    """De to beskeder i et chat-kald: systemprompten med reglerne og brugerbeskeden med kilder og spørgsmål."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def post_json(
    base_url: str, path: str, body: dict, *, service: str, model: str, timeout: int,
    extra_headers: dict[str, str] | None = None, known_errors: dict[int, str] | None = None,
) -> object:
    """Send body som JSON til tjenesten, og returnér svaret som Python-data.

    Alle fejl bliver til RuntimeError med en besked, der kan vises til brugeren. api.py gør dem til HTTP 503.
    known_errors giver bestemte HTTP-statuskoder deres egen besked.
    """
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **(extra_headers or {})},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:  # Skal stå før OSError, fordi en HTTPError også er en OSError.
        if known_errors and error.code in known_errors:
            raise RuntimeError(known_errors[error.code]) from error
        detail = error.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"{service} returned HTTP {error.code} for {model}: {detail}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Could not reach {service} at {base_url}: {error}") from error
    except ValueError as error:
        raise RuntimeError(f"{service} returned an unreadable JSON response.") from error


def reply_text(content: object, *, service: str) -> str:
    """Svarets tekst uden mellemrum og linjeskift i enderne. Stop, hvis svaret ikke indeholdt nogen tekst."""
    if not isinstance(content, str):
        raise RuntimeError(f"{service} returned no message content.")
    return content.strip()
