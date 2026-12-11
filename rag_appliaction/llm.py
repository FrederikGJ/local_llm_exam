"""Clients for the chat models: the local LLM in Ollama and, optionally, Mistral's cloud API for comparison.

Only the chat call differs between the two. Retrieval, embeddings (bge-m3 in Ollama) and the prompt are the same.
"""

import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import Settings
from .schemas import LlmChoice


def chat(system: str, user: str, *, llm: LlmChoice, settings: Settings) -> tuple[str, str]:
    """Ask the chosen model. Returns the reply and the name of the model that wrote it."""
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
    """Return the local model's reply to one question. Sampling settings come from the Ollama model itself."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        # Thinking models (e.g. qwen3.5) think by default and can spend the whole token budget on it,
        # leaving the answer empty. Models without thinking ignore this.
        "think": False,
        # Caps the reply, so a small model that starts repeating itself stops in time.
        "options": {"num_predict": max_tokens},
    }
    request = Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            payload = json.load(response)
    except HTTPError as error:
        detail = error.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code} for {model}: {detail}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Could not reach Ollama at {base_url}: {error}") from error
    except ValueError as error:
        raise RuntimeError("Ollama returned an unreadable JSON response.") from error

    content = payload.get("message", {}).get("content") if isinstance(payload, dict) else None
    if not isinstance(content, str):
        raise RuntimeError("Ollama returned no message content.")
    return content.strip()


def chat_mistral(
    system: str, user: str, *, model: str, base_url: str, api_key: str, max_tokens: int, temperature: float,
) -> str:
    """Return Mistral's reply to one question. Only used to compare with the local model.

    Ministral is not a reasoning model, so the reply is plain text like Ollama's with think=False.
    """
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,  # the same cap as num_predict for Ollama
        "temperature": temperature,
    }
    request = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except HTTPError as error:  # before OSError, because HTTPError is an OSError
        if error.code == 401:
            raise RuntimeError("Mistral rejected the API key (HTTP 401). Check MISTRAL_API_KEY.") from error
        if error.code == 429:
            raise RuntimeError("Mistral rate limit reached (HTTP 429). Wait a moment and try again.") from error
        detail = error.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"Mistral returned HTTP {error.code} for {model}: {detail}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Could not reach Mistral at {base_url}: {error}") from error
    except ValueError as error:
        raise RuntimeError("Mistral returned an unreadable JSON response.") from error

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not isinstance(content, str):
        raise RuntimeError("Mistral returned no message content.")
    return content.strip()
