# Lejebolig · lokal LLM + RAG

Anden halvdel af sammenligningsøvelsen. Den lokale LLM forudsiger husleje ud fra areal for de samme 6 testcases som regressionen. Eksperimentet er kørt med to modeller. Resultater og diskussion står i [`../README.md`](../README.md).

## Hvad LLM'en har adgang til

| Del | Indhold |
| --- | --- |
| RAG-samling | De 294 træningsrækker fra `../regression/dataset.csv`, én kort tekst pr. række, fx `Apartment in Copenhagen, 88 m². Monthly rent: 19850 DKK.` Ingen testrækker. |
| Lager | `.cache/rag/rent_examples.sqlite3`. Samme tabeller som `rag.ingest` (`rag_index`, `rag_chunks`), men en separat fil, så eksemplerne ikke blandes med vidensbiblioteket. |
| Embeddings | `bge-m3` via Ollama, samme klient som `rag.ingest` (`rag.embeddings.embed_texts`). |
| Retrieval | Søgeteksten `Apartment in Copenhagen, <areal> m². Monthly rent:` embeddes. Alle 294 eksempler rangeres efter cosine similarity, og top 5 kommer med i prompten. |
| LLM | `qwen:0.5b-chat-v1.5-q2_K` og `qwen3.5:2b` med samme prompt og indstillinger. `temperature 0` og `seed 42`, så kørslen kan gentages. `qwen3.5:2b` ræsonnerer som standard før svaret (thinking). Det er slået fra med `--no-think`. |
| Svarformat | Ollamas structured output (`format` med et JSON-schema) tvinger svaret til `{"monthly_rent_dkk": <heltal>}`. |
| Uden RAG | Samme LLM og systemprompt, men uden eksempler. Bruges til at se, hvad retrieval ændrer. |

`load_dataset()` i `llm_rag_predict.py` returnerer kun arealet fra testrækkerne. Testlejen indlæses først i `compare.py` og i notebookens afsnit 4.3, når fejlen skal måles. LLM'en får kun tekst. Den kalder ikke regressionsmodellen og kører ingen kode.

`retrieval_log_<label>.md` viser for hver testcase de hentede eksempler med cosine-score, den fulde prompt og LLM'ens rå svar. Der er én log pr. model.

## Prompt og 4T

Systemprompten står i `SYSTEM_PROMPT` i `llm_rag_predict.py`:

| T | I prompten |
| --- | --- |
| Traits | "an experienced rental valuer for the Copenhagen apartment market" |
| Task | Estimér den annoncerede månedlige husleje ud fra arealet, uden aconto og depositum. Med RAG: brug eksemplerne fra træningsdata. |
| Tone | Præcis og saglig, ingen forklaring. |
| Target | Et program læser svaret og sammenligner det med andre estimater, så svaret skal være JSON. |

Prompterne er på engelsk. I en hurtig prøve før JSON-tvangen svarede `qwen:0.5b` på dansk med tekst uden tal, mens den på engelsk gav tal.

## Kør

`docker compose up -d` i `ollama/` henter `qwen3.5:2b` og `bge-m3` (se [`ollama/README.md`](../../ollama/README.md)). Hent `qwen:0.5b` én gang med `docker compose exec ollama ollama pull qwen:0.5b-chat-v1.5-q2_K` i `ollama/`. Python-miljøet er beskrevet i [`../regression/README.md`](../regression/README.md#kør).

Script fra projektroden, én kørsel pr. model:

```bash
python -m experiments.experiment_rag.llm_rag_predict --llm qwen:0.5b-chat-v1.5-q2_K --label qwen0.5b
python -m experiments.experiment_rag.llm_rag_predict --llm qwen3.5:2b --no-think --label qwen3.5-2b
```

Hver kørsel bygger RAG-samlingen, spørger LLM'en med og uden RAG og gemmer `predictions_llm_<label>.csv` og `retrieval_log_<label>.md`. `../compare.py` samler alle kørsler i én tabel. `--no-think` slår ræsonnement fra for thinking-modeller og ignoreres af andre. Brug `-k` til et andet antal eksempler og `--ollama-url` ved en anden port.

Notebook med de samme trin, tabeller og grafer. Den er skrevet til `qwen:0.5b`-kørslen og kalder `rag-llm`, som nu er `qwen3.5:2b` med thinking slået til. Den skal derfor rettes, før den køres igen:

```bash
jupyter notebook experiments/experiment_rag/llm_rag.ipynb
```

Kør `python experiments/regression/train_linear_regression.py` først, hvis `../regression/predictions_regression.csv` mangler. Notebookens afsnit 4.3 sammenligner med den.
