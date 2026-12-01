# RAG-applikation: Ny i Danmark

Appen besvarer spørgsmål om at flytte til og bo i Danmark ud fra vidensbiblioteket i [`viden_bibliotek/`](viden_bibliotek/) og viser kildelinks til svaret. Svarene genereres af den lokale LLM i Ollama. Backenden (FastAPI) sender svaret som JSON, og Streamlit-appen viser det. Spørgsmål uden for emnet og spørgsmål, som kilderne ikke dækker, får et fast svar uden kilder.

```text
spørgsmål ─▶ bge-m3-embedding ─▶ cosine mod alle chunks i indekset
          ─▶ ingen relevante chunks?  ja ─▶ out_of_scope eller no_match (fast svar, ingen LLM)
          ─▶ nummererede kilder + 4T-prompt ─▶ rag-llm ─▶ NO_ANSWER? ─▶ no_match
                                                      └▶ svar med [1]-henvisninger + kilder
```

## Kom i gang

Kræver Docker og Python 3.10 eller nyere. Kør alle kommandoer fra projektroden.

1. Start Ollama. Første gang hentes `qwen3.5:2b` og `bge-m3` (ca. 4 GB).

   ```bash
   cd ollama
   docker compose up -d                # starter Ollama i baggrunden og henter modellerne
   docker compose logs -f model-init   # viser hentningen live, vent på "Klar: rag-llm -> ..."
   cd ..
   ```

   `logs -f` er kun til at følge med, så du kan se, hvornår modellerne er klar. Ctrl+C stopper visningen, ikke containerne.

2. Opret Python-miljøet og installér pakkerne.

   ```bash
   python -m venv .venv
   source .venv/bin/activate           # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r rag_appliaction/requirements.txt
   ```

3. Byg søgeindekset. Det skal kun gøres igen, når `viden_bibliotek/` ændres.

   ```bash
   python -m rag.ingest
   ```

4. Start backenden i terminal 1.

   ```bash
   uvicorn rag_appliaction.api:app --port 8000
   ```

5. Start appen i terminal 2. Aktivér `.venv` her også. Åbn derefter http://localhost:8501.

   ```bash
   streamlit run rag_appliaction/streamlit_app.py
   ```

Næste gang: `docker compose up -d` i `ollama/`, aktivér `.venv` og kør trin 4 og 5. Stop med Ctrl+C i begge terminaler og `docker compose stop` i `ollama/`.

## API

Streamlit-appen bruger kun dette API, og en anden frontend kan bruge det på samme måde. Alt er JSON. CORS er åbent som standard, så en frontend kan køre på en anden port (se `RAG_CORS_ORIGINS`). Interaktiv dokumentation, hvor endpoints kan afprøves: http://localhost:8000/docs.

```bash
curl -X POST http://localhost:8000/api/answer -H "Content-Type: application/json" -d '{"question": "How do I get a CPR number?"}'
```

### `POST /api/answer`

Request:

```json
{ "question": "How much holiday am I entitled to when working in Denmark?" }
```

Response (forkortet, `answer` viser formatet og ikke et rigtigt modelsvar):

```json
{
  "status": "answered",
  "answer": "You are entitled to 25 days of holiday per year [1]. You earn 2.08 days of paid holiday for every month you work [1].",
  "sources": [
    {
      "id": 1,
      "title": "Rules and rights - when working in Denmark",
      "location": "Page 4",
      "page": 4,
      "section": null,
      "url": "https://workindenmark.dk/media/ejig5wc4/rules-and-rights-when-working-in-denmark.pdf#page=4",
      "score": 0.7985,
      "text": "... According to Danish holiday rules, you have, as a worker, an entitlement ..."
    }
  ],
  "retrieval": { "top_score": 0.7985, "median_score": 0.5589 }
}
```

| `status` | Betydning | Frontenden viser |
| --- | --- | --- |
| `answered` | Svaret bygger på kilderne. | `answer` og listen `sources`. `[1]` i svaret svarer til kilden med `id` 1. |
| `no_match` | Spørgsmålet handler om livet i Danmark, men kilderne svarer ikke på det. | `answer` (fast tekst med henvisning til lifeindenmark.dk). `sources` er tom. |
| `out_of_scope` | Spørgsmålet handler ikke om at flytte til eller bo i Danmark. | `answer` (fast tekst om, hvad appen kan). `sources` er tom. |

Felter i `sources`:

| Felt | Indhold |
| --- | --- |
| `id` | Kildens nummer i svarets henvisninger. Henvisninger til numre, der ikke findes, fjernes fra svaret. |
| `title`, `location` | Dokumentets titel og en læsbar placering, fx `Page 4` eller `Section 4: CPR NUMBER ...`. |
| `page`, `section` | Sidetal i PDF'en eller afsnit i den generelle vidensbase. Det andet felt er `null`. |
| `url` | Link til kilden, til siden når PDF'en har et direkte link. `null` for den generelle vidensbase, som ikke har links. |
| `score` | Cosine similarity mellem spørgsmålet og den bedste tekstbid fra kilden. |
| `text` | Teksten, LLM'en fik fra kilden. Kan vises som uddrag. |

En kilde er én side eller ét afsnit. Flere chunks fra samme side samles i én kilde. `retrieval` viser, hvordan spørgsmålet blev vurderet (se nedenfor), og kan ignoreres af frontenden.

Fejl: `422`, hvis `question` mangler, er tom eller er over 1000 tegn. `503` med `detail`, hvis indekset mangler, eller Ollama ikke svarer.

### `GET /api/health`

Svarer `200` med `"ok": true`, når indekset er indlæst, og Ollama har både LLM- og embeddingmodellen. Ellers `503` med en liste i `problems`.

## Out-of-scope og no-match

Spørgsmålet embeddes og sammenlignes med alle 587 chunks. Cosine-scoren alene skelner dårligt. Korte spørgsmål som »What is SU?« har lav score mod alt (bedste 0,45), mens »How do I get a fishing licence in Denmark?« har høj score mod meget (0,63), selvom intet handler om fiskeri. Derfor bruges medianscoren over alle chunks som spørgsmålets baseline:

1. **Relevant:** en chunk er relevant, når dens score ligger mindst `RAG_MIN_MARGIN` (0,15) over medianen. Op til `RAG_TOP_K` (4) relevante chunks går til LLM'en.
2. **Ingen relevante chunks:** er den bedste score under `RAG_SCOPE_MIN_SCORE` (0,55), ligger spørgsmålet langt fra alt i biblioteket og er `out_of_scope`. Ellers er det `no_match`. LLM'en kaldes ikke.
3. **LLM'en:** finder den ikke svaret i kilderne, skal den svare `NO_ANSWER`. Det giver også `no_match`.

Tærsklerne er valgt ud fra 67 håndmærkede spørgsmål i [`evaluate_scope.py`](evaluate_scope.py), som kun tester retrieval:

| Forventet ↓ / vurdering → | relevant | no_match | out_of_scope |
| --- | ---: | ---: | ---: |
| relevant (39) | **38** | 1 | 0 |
| no_match (12) | 5 | **6** | 1 |
| out_of_scope (16) | 2 | 0 | **14** |

38 af 39 besvarbare spørgsmål når frem til LLM'en. 21 af 28 spørgsmål, der ikke skal besvares, stoppes allerede ved retrieval. Resten, fx »What is the income tax rate in Germany?«, får relevante chunks om dansk skat og afhænger af, at LLM'en svarer `NO_ANSWER`. En margin på 0,17 stopper flere af dem, men afviser også »How do I find an apartment in Copenhagen?«. Vi har valgt at afvise for lidt frem for for meget. Spørgsmålene er de samme, som tærsklerne er valgt på, så tallene er optimistiske. Kør scriptet igen, når biblioteket eller embeddingmodellen ændres:

```bash
python -m rag_appliaction.evaluate_scope
```

Trin 3 er testet i én kørsel med `qwen3.5:2b` på de 7 spørgsmål, der slap igennem retrieval, og 4 kontrolspørgsmål, som kilderne kan besvare:

- **3 af 7 blev `no_match`.** Modellen svarede `NO_ANSWER` på skat i Tyskland, flytning til Canada og billigste mobilabonnement. Den skriver det ofte inde i en sætning, så backenden leder efter ordet hvor som helst i svaret.
- **2 af 7 blev bløde afvisninger.** Ved åbningstider og registrering af en båd skrev modellen med egne ord, at kilderne ikke dækker spørgsmålet, men uden `NO_ANSWER`. De fik derfor status `answered`.
- **2 af 7 fik et svar, de ikke skulle have.** Ved togkortet henviste modellen til Rejseplanen. Ved »What is the best gym in Aarhus?« opfandt den navne på fitnesscentre og henviste til en kilde, der ikke nævner dem.
- **Alle 4 kontrolspørgsmål blev besvaret** med henvisninger.

## Prompt og 4T

Prompten står i [`prompts.py`](prompts.py). Kilderne sendes nummererede i brugerbeskeden, fx `[1] Rules and rights - when working in Denmark (Page 4)` efterfulgt af teksten.

| T | I `SYSTEM_PROMPT` |
| --- | --- |
| Traits | En venlig og omhyggelig guide for nyankomne, der kender de danske systemer (opholdstilladelse, CPR, MitID, skat, sundhed, bolig, arbejde). |
| Task | Svar kun ud fra de nummererede kilder, henvis med `[n]`, og svar `NO_ANSWER`, hvis kilderne ikke dækker spørgsmålet. Gæt aldrig. |
| Tone | Enkelt og venligt sprog med korte sætninger. Forklar danske begreber første gang. |
| Target | En nyankommen, der ikke kender systemet og måske ikke taler dansk. Samme sprog som spørgsmålet, højst 150 ord, nummereret liste ved trin. |

De faste svar ved `out_of_scope` og `no_match` er på engelsk, fordi målgruppen er internationale tilflyttere.

## Konfiguration

Miljøvariabler. Uden dem bruges standardværdierne. I PowerShell: `$env:RAG_TOP_K = "5"` før `uvicorn`.

| Variabel | Standard | Betydning |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama-serveren. |
| `RAG_LLM_MODEL` | `rag-llm` | Chatmodellen. Aliasset fra `ollama/` med temperature og num_ctx. |
| `RAG_DB` | `.cache/rag/knowledge.sqlite3` | Indekset fra `rag.ingest`. Embeddingmodellen læses herfra. |
| `RAG_TOP_K` | `4` | Højst så mange chunks går til LLM'en. |
| `RAG_MIN_MARGIN` | `0.15` | Hvor meget over medianen en chunk skal score for at være relevant. |
| `RAG_SCOPE_MIN_SCORE` | `0.55` | Under denne bedste score er et spørgsmål uden relevante chunks `out_of_scope`. |
| `RAG_MAX_ANSWER_TOKENS` | `400` | Loft over svarets længde, så en model, der gentager sig selv, stopper. |
| `RAG_CORS_ORIGINS` | `*` | Kommasepareret liste over tilladte frontend-adresser, fx `http://localhost:5173`. |

## Filer

| Fil | Indhold |
| --- | --- |
| [`streamlit_app.py`](streamlit_app.py) | Streamlit-appen. Kalder kun API'et og viser svar, kilder og retrieval-scorer. |
| [`api.py`](api.py) | FastAPI-appen med `/api/answer` og `/api/health`. |
| [`schemas.py`](schemas.py) | JSON-kontrakten med frontenden (request og response). |
| [`pipeline.py`](pipeline.py) | Flowet: retrieval, vurdering af relevans, kilder, LLM-kald og `NO_ANSWER`. |
| [`retrieval.py`](retrieval.py) | Indlæser indekset og rangerer chunks efter cosine similarity. |
| [`prompts.py`](prompts.py) | Systemprompten med 4T og de faste svar. |
| [`llm.py`](llm.py) | Kald til Ollamas chat-API. |
| [`config.py`](config.py) | Standardværdier og miljøvariabler. |
| [`evaluate_scope.py`](evaluate_scope.py) | Tjek af tærsklerne på håndmærkede spørgsmål. |

## Begrænsninger

- **Svarene er langsomme uden GPU.** Med standardmodellen `qwen3.5:2b` tog et svar 10-50 sekunder på en laptop uden GPU. Afvisninger, der stoppes ved retrieval, tager under et sekund. Modellen tænker som standard før svaret. `llm.py` slår det fra (`think: false`), fordi den ellers brugte hele token-loftet på at tænke og gav et tomt svar.
- **Modellen bestemmer kvaliteten.** Med `qwen3.5:2b` svarede appen med `[n]`-henvisninger og på spørgsmålets sprog, og svarene var stort set rigtige i vores stikprøver. Den først brugte `qwen:0.5b-chat-v1.5-q2_K` fik de samme kilder, men svarede ofte forkert. På »Can I get a CPR number if I live in an Airbnb?« svarede den ja, selvom kilden siger nej. Den gentog sig selv og overholdt hverken `[n]` eller `NO_ANSWER`. Også `qwen3.5:2b` fanger kun en del af de spørgsmål, kilderne ikke dækker, og kan opfinde detaljer (se testen under Out-of-scope og no-match).
- **Den generelle vidensbase har ingen links.** Dens 235 af 587 chunks får `url: null`. Får hvert afsnit en kildelinje, kan `rag.ingest` gemme den som `source_url`.
- **Tærsklerne er kalibreret på få spørgsmål** og skal tjekkes igen med `evaluate_scope.py`, hvis biblioteket eller embeddingmodellen ændres.
