# RAG-applikation: Ny i Danmark

Appen besvarer spørgsmål om at flytte til og bo i Danmark ud fra vidensbiblioteket i [`viden_bibliotek/`](viden_bibliotek/) og viser kildelinks til svaret. Biblioteket er tekstudtræk af 12 engelsksprogede PDF-vejledninger fra danske myndigheder, kommuner, en uddannelsesinstitution og EU-Kommissionen. Titel, udgiver og link for hver står i [`scripts/pdf_sources.json`](../scripts/pdf_sources.json). Svarene genereres af den lokale LLM i Ollama. Backenden (FastAPI) sender svaret som JSON, og Streamlit-appen viser det. Til sammenligning kan Mistrals cloud-model skrive svaret i stedet, hvis backenden har en API-nøgle (se [Sammenligning med Mistral](#sammenligning-med-mistral-valgfri)). Spørgsmål uden for emnet og spørgsmål, som kilderne ikke dækker, får et fast svar uden kilder.

```text
spørgsmål ─▶ bge-m3-embedding ─▶ cosine mod alle chunks i indekset
          ─▶ ingen relevante chunks?  ja ─▶ out_of_scope eller no_match (fast svar, ingen LLM)
          ─▶ nummererede kilder + 4T-prompt ─▶ rag-llm ─▶ NO_ANSWER? ─▶ no_match
                                                      └▶ svar med [1]-henvisninger + kilder
```

## Kom i gang

Appen kan køre helt i Docker eller med et Python-miljø, hvor kodeændringer slår igennem uden at bygge et image. Kør alle kommandoer fra projektroden.

### Alt i Docker

Kræver kun Docker. Ollama, backenden og Streamlit-appen kører som gruppen `llm-local` (se [`ollama/README.md`](../ollama/README.md)).

```bash
cd ollama
docker compose up -d --build
```

Første gang hentes `qwen3.5:2b` og `bge-m3` (ca. 4 GB), og søgeindekset bygges. Det tager flere minutter. Åbn derefter http://localhost:8501. API'et ligger på http://localhost:8000.

Næste gang: start gruppen `llm-local` i Docker Desktop eller kør `docker compose start` i `ollama/`. Efter ændringer i koden eller i `viden_bibliotek/` skal imaget bygges igen med `docker compose up -d --build` (se [Efter ændringer i koden](../ollama/README.md#efter-ændringer-i-koden)).

### Med Python-miljø

Kræver Docker og Python 3.10 eller nyere.

1. Start Ollama. Første gang hentes `qwen3.5:2b` og `bge-m3` (ca. 4 GB).

   ```bash
   cd ollama
   docker compose up -d model-init     # starter kun Ollama i baggrunden og henter modellerne
   docker compose logs -f model-init   # viser hentningen live, vent på "Klar: rag-llm -> ..."
   cd ..
   ```

   `logs -f` er kun til at følge med, så du kan se, hvornår modellerne er klar. Ctrl+C stopper visningen, ikke containerne. Start ikke hele gruppen med `docker compose up -d`, for så optager `rag-api` og `rag-streamlit` port 8000 og 8501. Kører de allerede, så stop dem med `docker compose stop rag-api rag-streamlit`.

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

Næste gang: `docker compose up -d model-init` i `ollama/`, aktivér `.venv` og kør trin 4 og 5. Stop med Ctrl+C i begge terminaler og `docker compose stop` i `ollama/`.

## API

Streamlit-appen bruger kun dette API, og en anden frontend kan bruge det på samme måde. Alt er JSON. CORS er åbent som standard, så en frontend kan køre på en anden port (se `RAG_CORS_ORIGINS`). Interaktiv dokumentation, hvor endpoints kan afprøves: http://localhost:8000/docs.

```bash
curl -X POST http://localhost:8000/api/answer -H "Content-Type: application/json" -d '{"question": "How do I register for a CPR number when I move to Denmark?"}'
```

### `POST /api/answer`

Request:

```json
{ "question": "How much holiday am I entitled to when working in Denmark?" }
```

| Felt | Standard | Betydning |
| --- | --- | --- |
| `question` | påkrævet | Spørgsmålet, 1-1000 tegn. |
| `use_rag` | `true` | `false` springer retrieval over, og modellen svarer ud fra sin egen viden uden kilder. |
| `llm` | `"local"` | `"local"`: den lokale LLM i Ollama. `"mistral"`: Mistrals cloud-API, kun til sammenligning (se [Sammenligning med Mistral](#sammenligning-med-mistral-valgfri)). |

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
  "retrieval": { "top_score": 0.7985, "median_score": 0.5675 },
  "llm_model": "rag-llm"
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
| `title`, `location` | Dokumentets titel og en læsbar placering, fx `Page 4`. |
| `page`, `section` | `page` er sidetallet i PDF'en. `section` er `null` for alle nuværende kilder og bruges kun, hvis en tekstfil er delt i afsnit med `[SECTION …]` i stedet for sider. |
| `url` | Link til kilden. Til selve siden, når PDF'en har et direkte link, ellers til udgiverens webside. |
| `score` | Cosine similarity mellem spørgsmålet og den bedste tekstbid fra kilden. |
| `text` | Teksten, LLM'en fik fra kilden. Kan vises som uddrag. |

En kilde er én side i en PDF. Flere chunks fra samme side samles i én kilde. `retrieval` viser, hvordan spørgsmålet blev vurderet (se nedenfor), og kan ignoreres af frontenden. `llm_model` er den model, der fik spørgsmålet, fx `rag-llm` eller `ministral-14b-2512`. Den er `null`, når spørgsmålet blev stoppet ved retrieval, og ingen LLM blev kaldt.

Fejl: `422`, hvis `question` mangler, er tom eller er over 1000 tegn, eller hvis `llm` ikke er `local` eller `mistral`. `400`, hvis `llm` er `mistral`, men backenden ikke har `MISTRAL_API_KEY`. `503` med `detail`, hvis indekset mangler, Ollama ikke svarer, eller Mistral giver en fejl (forkert nøgle, rate limit eller netværk).

### `GET /api/health`

Svarer `200` med `"ok": true`, når indekset er indlæst, og Ollama har både LLM- og embeddingmodellen. Ellers `503` med en liste i `problems`. `mistral_model` er Mistral-modellen, når backenden har en nøgle, ellers `null`. Health kalder aldrig Mistral, fordi Streamlit kalder health ved hvert klik og ellers hurtigt ville ramme Mistrals rate limit. En forkert nøgle viser sig derfor først ved det første spørgsmål.

## Out-of-scope og no-match

Spørgsmålet embeddes og sammenlignes med alle 635 chunks. Cosine-scoren alene skelner dårligt. »What is the speed limit on motorways?« har lav score mod alt (bedste 0,51), selvom biblioteket dækker emnet, mens »How do I get a fishing licence in Denmark?« har høj score mod meget (0,63), selvom intet handler om fiskeri. Derfor bruges medianscoren over alle chunks som spørgsmålets baseline:

1. **Relevant:** en chunk er relevant, når dens score ligger mindst `RAG_MIN_MARGIN` (0,17) over medianen. Op til `RAG_TOP_K` (4) relevante chunks går til LLM'en.
2. **Ingen relevante chunks:** er den bedste score under `RAG_SCOPE_MIN_SCORE` (0,55), ligger spørgsmålet langt fra alt i biblioteket og er `out_of_scope`. Ellers er det `no_match`. LLM'en kaldes ikke.
3. **LLM'en:** finder den ikke svaret i kilderne, skal den svare `NO_ANSWER`. Det giver også `no_match`.

Tærsklerne er valgt og målt på 78 håndmærkede spørgsmål i [`evaluate_scope.py`](evaluate_scope.py), som kun tester retrieval. Mærkerne er sat ved at læse PDF'erne, før scorerne blev set. Spørgsmålene er derefter delt tilfældigt i to halvdele på 39. Tærsklerne er valgt på den ene (`tuning`), og tallene herunder er målt på den anden (`held_out`), som ikke indgik i valget:

| Forventet ↓ / vurdering → | relevant | no_match | out_of_scope |
| --- | ---: | ---: | ---: |
| relevant (20) | **19** | 1 | 0 |
| no_match (10) | 1 | **6** | 3 |
| out_of_scope (9) | 4 | 0 | **5** |

19 af 20 besvarbare spørgsmål når frem til LLM'en. 14 af 19 spørgsmål, der ikke skal besvares, stoppes allerede ved retrieval. De sidste 5, fx »What is a good recipe for chocolate cake?«, får relevante chunks, her fra kostrådene, og afhænger af, at LLM'en svarer `NO_ANSWER`. På `tuning` var tallene 19 af 20 og 11 af 19.

Marginen er valgt efter en regel, der lå fast, før scorerne blev set: mindst 19 af de 20 besvarbare `tuning`-spørgsmål skal nå LLM'en, og blandt de værdier vælges den, der giver flest rigtige vurderinger. Det gav 0,17. Vi vil hellere afvise for lidt end for meget. En margin på 0,19 stopper tre flere på `tuning`, men afviser også to besvarbare spørgsmål mere. Tre spørgsmål om livet i Danmark, som PDF'erne ikke nævner eller kun nævner i forbifarten, fx »What is a logiværtserklæring?«, scorer så lavt mod alt, at de får det faste svar for `out_of_scope` i stedet for `no_match`. Kør scriptet igen, når biblioteket eller embeddingmodellen ændres:

```bash
python -m rag_appliaction.evaluate_scope
```

Trin 3 er testet i én kørsel med `qwen3.5:2b` på de 13 spørgsmål fra begge halvdele, der slap igennem retrieval, og 7 kontrolspørgsmål, som kilderne kan besvare (4 på engelsk og 3 på dansk):

- **7 af 13 blev `no_match`.** Modellen svarede `NO_ANSWER` på hovedstaden i Frankrig (på engelsk og dansk), skat i Tyskland, Brasiliens befolkningstal, kageopskriften, billigste mobilabonnement og bedste fitnesscenter i Aarhus. Den skriver det nogle gange inde i en sætning, så backenden leder efter ordet hvor som helst i svaret.
- **1 af 13 blev en blød afvisning.** Ved togkortet skrev modellen med egne ord, at kilderne ikke har prisen, men uden `NO_ANSWER`. Svaret fik derfor status `answered`.
- **5 af 13 fik et svar, de ikke skulle have.** Ved åbningstiderne for Borgerservice i Sønderborg brugte modellen tandlægevagtens åbningstid i Aarhus (lørdag 10-13) fra en adresseside og henviste til `www.sodborg.dk`, som ikke står i kilderne. Ved »Can I get a CPR number if I live in an Airbnb?« svarede den ja, selvom de kilder, den fik, ikke nævner Airbnb. Ved registrering af en båd opfandt den en fremgangsmåde og en myndighed (»Marinestyrelsen«) ud fra en side om indregistrering af biler. Ved dansk statsborgerskab blandede den registrering som borger sammen med statsborgerskab. Ved »Who is the best football player in the world?« svarede den ud fra en side om danske sportsfolk i »Live and Work in Denmark«.
- **Alle 7 kontrolspørgsmål blev besvaret** med henvisninger, men kun to holdt: svaret om sygedagpenge havde reglen rigtigt (op til 22 uger inden for 9 måneder), og svaret om batterier var rigtigt i hovedsagen. Ved »How do I get a CPR number?« hentede retrieval fire næsten ens adressesider fra »Welcome to Denmark« i stedet for siden om registrering, og modellen skrev, at man skal ringe 112 til »International Citizen Service Accident & Emergency line«, fordi adresselisten nævner ambulance lige efter CPR-ansøgning. Den længere formulering »How do I register for a CPR number when I move to Denmark?« henter i stedet siderne om registrering og gav et brugbart svar i to kørsler, så det er den, appen bruger som eksempel. Ved feriespørgsmålet gjorde den de tre ugers hovedferie til tre ekstra uger. Af de tre danske spørgsmål blev to besvaret på dansk, men med fejl og opfundne ord som »madavfall« og »afseptalt«, og »Hvordan får jeg et sundhedskort?« blev besvaret på engelsk med fremgangsmåden for grænsependlere.

## Sammenligning med Mistral (valgfri)

Opgaven kræver, at appens svar kommer fra en lokal LLM. Det gør de som standard. Mistral er et sammenligningsværktøj og ikke en del af kerneløsningen: samme retrieval, samme kilder og samme 4T-prompt, men en større model i skyen til at skrive svaret. Forskellen på svarene skyldes derfor kun modellen.

- **Modellen** er Ministral 3 14B (`ministral-14b-2512`). Den har åbne vægte ligesom modellerne i Ollama, men er 7 gange større end `qwen3.5:2b`. Den kunne i princippet køre lokalt, men kræver langt mere RAM, end Docker har på en laptop.
- **Embeddings forbliver lokale.** Ollama skal stadig køre for `bge-m3`, fordi indekset og tærsklerne bygger på den. Når Mistral er valgt, kaldes `rag-llm` ikke, og Ollama unloader den efter `OLLAMA_KEEP_ALIVE`.
- **I appen** har sidebaren to toggles, **Local LLM** og **Mistral (cloud)**, som altid står modsat hinanden. Local LLM er slået til ved start. Uden nøgle på backenden er begge grå, og Local LLM er slået til. Under hvert svar står den model, der skrev det.
- **Privatliv:** spørgsmålet og kildeteksterne sendes til Mistral. Nøglen findes kun i `rag-api` og sendes aldrig til frontenden.

Slå det til ved at skrive nøglen fra [console.mistral.ai](https://console.mistral.ai) i `ollama/.env` (se [`ollama/README.md`](../ollama/README.md#mistral-valgfri)) og køre `docker compose up -d` i `ollama/`. Med Python-miljøet læser `uvicorn` ikke `.env` selv. Kør `set -a; source ollama/.env; set +a` i terminal 1, før `uvicorn` startes. Streamlit skal ikke bruge nøglen.

```bash
curl -X POST http://localhost:8000/api/answer -H "Content-Type: application/json" -d '{"question": "How long can I get sickness benefit?", "llm": "mistral"}'
```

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

Miljøvariabler. Uden dem bruges standardværdierne. I PowerShell: `$env:RAG_TOP_K = "5"` før `uvicorn`. I Docker sætter [`ollama/docker-compose.yml`](../ollama/docker-compose.yml) `OLLAMA_URL`, `RAG_LLM_MODEL`, `RAG_DB`, `MISTRAL_API_KEY` og `MISTRAL_MODEL` for `rag-api`. Andre variabler tilføjes under `environment` dér. Streamlit-appen finder backenden via `RAG_API_URL` (standard `http://localhost:8000`).

| Variabel | Standard | Betydning |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama-serveren. |
| `RAG_LLM_MODEL` | `rag-llm` | Chatmodellen. Aliasset fra `ollama/` med temperature og num_ctx. |
| `RAG_DB` | `.cache/rag/knowledge.sqlite3` | Indekset fra `rag.ingest`. Embeddingmodellen læses herfra. |
| `RAG_TOP_K` | `4` | Højst så mange chunks går til LLM'en. |
| `RAG_MIN_MARGIN` | `0.17` | Hvor meget over medianen en chunk skal score for at være relevant. |
| `RAG_SCOPE_MIN_SCORE` | `0.55` | Under denne bedste score er et spørgsmål uden relevante chunks `out_of_scope`. |
| `RAG_MAX_ANSWER_TOKENS` | `400` | Loft over svarets længde, så en model, der gentager sig selv, stopper. |
| `RAG_CORS_ORIGINS` | `*` | Kommasepareret liste over tilladte frontend-adresser, fx `http://localhost:5173`. |
| `MISTRAL_API_KEY` | tom | Nøgle til Mistrals API. Tom betyder, at Mistral er slået fra, og at appen kun bruger den lokale model. |
| `MISTRAL_MODEL` | `ministral-14b-2512` | Mistral-modellen. Låst til en bestemt version, så svarene kan genskabes. |
| `MISTRAL_URL` | `https://api.mistral.ai/v1` | Mistrals API. |
| `MISTRAL_TEMPERATURE` | `0.2` | Samme som `LLM_TEMPERATURE` for `rag-llm`, så modellerne sammenlignes på lige vilkår. |

## Filer

| Fil | Indhold |
| --- | --- |
| [`streamlit_app.py`](streamlit_app.py) | Streamlit-appen. Kalder kun API'et og viser svar, kilder og retrieval-scorer. Har togglene til valg af model. |
| [`api.py`](api.py) | FastAPI-appen med `/api/answer` og `/api/health`. |
| [`schemas.py`](schemas.py) | JSON-kontrakten med frontenden (request og response). |
| [`pipeline.py`](pipeline.py) | Flowet: retrieval, vurdering af relevans, kilder, LLM-kald og `NO_ANSWER`. |
| [`retrieval.py`](retrieval.py) | Indlæser indekset og rangerer chunks efter cosine similarity. |
| [`prompts.py`](prompts.py) | Systemprompten med 4T og de faste svar. |
| [`llm.py`](llm.py) | Kald til Ollamas chat-API og (valgfrit) Mistrals. |
| [`config.py`](config.py) | Standardværdier og miljøvariabler. |
| [`evaluate_scope.py`](evaluate_scope.py) | Tjek af tærsklerne på håndmærkede spørgsmål. |
| [`Dockerfile`](Dockerfile) | Imaget `rag-app`, som `rag-ingest`, `rag-api` og `rag-streamlit` i [`ollama/docker-compose.yml`](../ollama/docker-compose.yml) bruger. |

## Begrænsninger

- **Svarene er langsomme uden GPU.** Med standardmodellen `qwen3.5:2b` tog et svar 10-50 sekunder på en laptop uden GPU. Afvisninger, der stoppes ved retrieval, tager under et sekund. Modellen tænker som standard før svaret. `llm.py` slår det fra (`think: false`), fordi den ellers brugte hele token-loftet på at tænke og gav et tomt svar.
- **Modellen bestemmer kvaliteten.** Retrieval afgør, hvad `qwen3.5:2b` får at se, men ikke hvordan den læser det. Den svarer med `[n]`-henvisninger, men fanger kun en del af de spørgsmål, kilderne ikke dækker, og kan opfinde detaljer eller læse en kilde forkert (se testen under Out-of-scope og no-match). Danske spørgsmål finder de rigtige engelske kilder, men modellen svarer i dårligt dansk med opfundne ord eller på engelsk.
- **Én kilde fylder meget, og ikke alle links går til siden.** »Welcome to Denmark« udgør 256 af de 635 chunks. Den og Sønderborg-guiden har ikke et direkte PDF-link, så 268 chunks linker til udgiverens webside og ikke til den side, teksten står på.
- **Afvisningen ved retrieval er grov og skal tjekkes, når biblioteket ændres.** Da biblioteket voksede fra 352 til 635 chunks, fik spørgsmål uden for emnet højere margin, fx »Who won the 2018 FIFA World Cup?« fra 0,14 til 0,17, fordi bredere kilder giver flere tilfældige match. Marginen blev derfor hævet fra 0,15 til 0,17. Tærsklerne bygger på 39 spørgsmål og skal vælges igen med `evaluate_scope.py`, hvis biblioteket eller embeddingmodellen ændres.
