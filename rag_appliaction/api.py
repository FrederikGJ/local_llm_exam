"""HTTP API for the frontend. Run from the project root:

    uvicorn rag_appliaction.api:app --port 8000

Interactive documentation: http://localhost:8000/docs
"""

import json
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import load_settings
from .pipeline import AnswerService
from .retrieval import IndexNotReady
from .schemas import AnswerRequest, AnswerResponse, HealthResponse, IndexInfo

settings = load_settings()
service = AnswerService(settings)

app = FastAPI(
    title="New in Denmark - RAG API",
    description="Answers questions about moving to and living in Denmark from the knowledge library, with source links.",
    version="0.1.0",
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])

UNAVAILABLE = {503: {"description": "The knowledge index is missing or Ollama cannot be reached."}}


@app.post("/api/answer", response_model=AnswerResponse, responses=UNAVAILABLE)
def answer(request: AnswerRequest) -> AnswerResponse:
    """Answer a question from the knowledge library. Check `status` before showing `sources`."""
    try:
        return service.answer(request.question, request.use_rag)
    except (IndexNotReady, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def ollama_models() -> set[str]:
    with urlopen(f"{settings.ollama_url.rstrip('/')}/api/tags", timeout=5) as response:
        names = {model["name"] for model in json.load(response)["models"]}
    return names | {name.removesuffix(":latest") for name in names}


@app.get("/api/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health() -> JSONResponse:
    """Whether the backend can answer: index loaded, Ollama reachable, both models pulled."""
    problems = []
    index = None
    try:
        index = IndexInfo(**service.index.stats())
    except IndexNotReady as error:
        problems.append(str(error))
    try:
        models = ollama_models()
        wanted = [settings.llm_model] + ([index.embedding_model] if index else [])
        problems += [f"Ollama does not have the model {name}." for name in wanted if name not in models]
    except (OSError, ValueError, KeyError) as error:
        problems.append(f"Could not reach Ollama at {settings.ollama_url}: {error}")
    body = HealthResponse(ok=not problems, llm_model=settings.llm_model, index=index, problems=problems)
    return JSONResponse(body.model_dump(), status_code=200 if body.ok else 503)
