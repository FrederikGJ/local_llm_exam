# Image til RAG-appen. Samme image bruges af rag-ingest, rag-api og rag-streamlit i ollama/docker-compose.yml.
# Build-context er projektroden (se .dockerignore), fordi appen også bruger pakken rag/.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY rag_appliaction/requirements.txt rag_appliaction/requirements.txt
RUN pip install -r rag_appliaction/requirements.txt

COPY rag/ rag/
COPY rag_appliaction/ rag_appliaction/

# Standard er backenden. Compose sætter kommandoen for de andre services.
EXPOSE 8000 8501
CMD ["uvicorn", "rag_appliaction.api:app", "--host", "0.0.0.0", "--port", "8000"]
