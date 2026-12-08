# Lokal LLM og RAG-appen i Docker

[`docker-compose.yml`](docker-compose.yml) kører hele løsningen som gruppen `llm-local`: Ollama, RAG-backenden (FastAPI) og Streamlit-appen. Som standard bruges `qwen3.5:2b` (~2,7 GB). Den kører på en laptop uden GPU, men et svar fra RAG-appen tager så 10-50 sekunder. Med en NVIDIA-GPU går det hurtigere (se nedenfor). Modellen kan ræsonnere før svaret (thinking). RAG-backenden slår det fra, fordi ræsonnementet ellers kan bruge hele svarets token-loft.

| Service | Indhold | Adresse |
| --- | --- | --- |
| `ollama` | Ollama-serveren. Modellerne ligger i volumen `ollama_data`. | http://localhost:11434 |
| `model-init` | Engangscontainer. Henter de modeller, der mangler, og opretter aliasset `rag-llm`. | |
| `rag-ingest` | Engangscontainer. Bygger søgeindekset i volumen `rag_index`, hvis det mangler. | |
| `rag-api` | Backenden. Image `rag-app` fra [`rag_appliaction/Dockerfile`](../rag_appliaction/Dockerfile). | http://localhost:8000/docs |
| `rag-streamlit` | Streamlit-appen. Samme image. | http://localhost:8501 |

Servicene starter i den rækkefølge. Hver venter på, at den forrige er klar eller færdig. `model-init` og `rag-ingest` står som »Exited (0)«, når de er færdige. Det er normalt.

## Start

Første gang skal gruppen oprettes fra terminalen. Docker Desktop kan kun starte og stoppe containere, der allerede findes.

```bash
cd ollama
cp .env.example .env            # valgfrit - uden .env bruges standardværdierne
docker compose up -d --build    # bygger rag-app, henter modellerne, bygger indekset og starter alt
```

Første gang tager det flere minutter. Modellerne fylder ca. 4 GB, og indekset kræver embeddings af alle 635 chunks. Kommandoen venter, til alt kører. Følg med i en anden terminal med `docker compose logs -f model-init rag-ingest`. Ctrl+C stopper kun visningen, ikke containerne.

Derefter startes og stoppes gruppen `llm-local` med play og stop i Docker Desktop eller med `docker compose start` og `docker compose stop` i `ollama/`. Modellerne og indekset bliver liggende og hentes eller bygges ikke igen.

Test:

```bash
curl http://localhost:8000/api/health    # "ok": true, når indekset og begge modeller er klar
curl http://localhost:11434/api/chat -d '{"model":"rag-llm","messages":[{"role":"user","content":"Hvad er et CPR-nummer?"}],"stream":false}'
```

RAG-appen skal altid kalde modellen **`rag-llm`**. Det er et alias, der peger på `OLLAMA_MODEL` med `temperature` og `num_ctx` fra `.env`. `model-init` henter også embeddingmodellen `EMBED_MODEL` (standard `bge-m3`, ~1,2 GB), som `rag/ingest.py`, backenden og `experiments/experiment_rag/` bruger.

### Efter ændringer i koden

Imaget `rag-app` indeholder `rag/` og `rag_appliaction/`, også `viden_bibliotek/`. Ændringer kommer først med, når det bygges igen:

```bash
docker compose up -d --build
```

Play i Docker Desktop bygger ikke imaget igen. Er `viden_bibliotek/` ændret, skal indekset også bygges om. Sæt `RAG_REINDEX=1` i `.env`, kør kommandoen ovenfor, og sæt den tilbage til `0`. Ellers bygges indekset om ved hver start.

### Kun Ollama

Til Python-miljøet i [`rag_appliaction/README.md`](../rag_appliaction/README.md#med-python-miljø) og til `experiments/`:

```bash
docker compose up -d model-init     # starter kun ollama og model-init
docker compose logs -f model-init   # vent på "Klar: rag-llm -> ..."
```

Så optager `rag-api` og `rag-streamlit` ikke port 8000 og 8501, som uvicorn og Streamlit skal bruge. Kører de allerede, så stop dem med `docker compose stop rag-api rag-streamlit`.

## Skift model

1. Ret `OLLAMA_MODEL` i `.env` til en model fra [ollama.com/library](https://ollama.com/library).
2. Kør `docker compose up -d`. Så hentes den nye model, og `rag-llm` peger på den.

Skiftes `EMBED_MODEL`, skal indekset også bygges om med `RAG_REINDEX=1` (se ovenfor).

Eksempler:

| Maskine | `OLLAMA_MODEL` | Størrelse |
|---|---|---|
| Laptop uden GPU (standard) | `qwen3.5:2b` | ~2,7 GB |
| Meget svag maskine, kun til test | `qwen:0.5b-chat-v1.5-q2_K` | ~0,3 GB |
| GPU med 8-12 GB VRAM | `qwen3.5:9b` | ~7 GB |
| Stor GPU med 24 GB+ VRAM | `qwen3.8:27b` | ~18 GB |

Gamle modeller fylder på disken. Se dem med `docker compose exec ollama ollama list`, og slet med `docker compose exec ollama ollama rm <model>`.

## Med NVIDIA GPU

Kræver NVIDIA-driver og [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose exec ollama ollama ps   # PROCESSOR skal vise "100% GPU"
```

## Stop

`docker compose stop` eller stop i Docker Desktop stopper alle containerne. `docker compose down` sletter dem også, så næste start skal ske med `docker compose up -d` fra terminalen. Modellerne og indekset bliver liggende i volumenerne `ollama_data` og `rag_index`. Brug `docker compose down -v` for også at slette dem.

Docker Desktop kan ikke slette imaget `rag-app`, så længe en container bruger det, heller ikke en stoppet. Slet containerne først, fx med `docker compose down`.
