"""Client for Ollama's local chat API."""

import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def chat(system: str, user: str, *, model: str, base_url: str, max_tokens: int) -> str:
    """Return the model's reply to one question. Sampling settings come from the Ollama model itself."""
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
