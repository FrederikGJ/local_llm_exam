# Sammenligningsøvelse: lineær regression mod lokal LLM + RAG

Et lille eksperiment ved siden af applikationen. Spørgsmålet er, om en lokal sprogmodel med retrieval kan forudsige husleje lige så godt som en specialiseret model. Begge metoder estimerer den annoncerede månedlige husleje for en lejlighed i København ud fra arealet i m², og de måles på de samme seks testcases.

**Kort fortalt.** Lineær regression har den laveste MAE med 976 kr. Med den lille `qwen:0.5b` får LLM + RAG 2.138 kr., fordi modellen bare gentager lejen fra ét af de hentede eksempler. Med den større `qwen3.5:2b` falder fejlen til 1.015 kr., næsten som regressionen. Den kopierer kun, når testarealet findes præcist blandt eksemplerne, og lægger sig ellers mellem dem.

| Sti | Indhold |
|:---|:---|
| [`regression/`](regression/) | Datasættet, det faste split og den lineære regression (script og notebook) |
| [`experiment_rag/`](experiment_rag/) | Lokal LLM + RAG (script og notebook) og en retrieval-log pr. model |
| [`compare.py`](compare.py) | Samler forudsigelserne i [`results.md`](results.md) |

## Design

Datasættet [`regression/dataset.csv`](regression/dataset.csv) har 300 lejligheder: 10 rigtige BoligPortal-annoncer og 290 genererede rækker. Kolonnen `split` deler det i 294 træningsrækker og 6 testrækker, nemlig to rigtige annoncer (85 og 117 m²) og fire genererede (31, 60, 99 og 141 m²). Detaljerne står i [`regression/README.md`](regression/README.md).

Tre metoder får de samme testarealer. **Regressionen** tilpasses de 294 træningsrækker. **LLM + RAG** får testarealet og de fem mest lignende træningsrækker som tekst, hentet med `bge-m3`-embeddings og cosine similarity. Den kalder ikke regressionsmodellen. **LLM uden RAG** får kun testarealet og viser, hvad retrieval tilfører. LLM-metoderne køres med to modeller, `qwen:0.5b-chat-v1.5-q2_K` (0,5B parametre, 2-bit) og `qwen3.5:2b` (ca. 2B parametre, 8-bit), med samme prompt, retrieval og indstillinger. Ingen af metoderne ser testlejen, som kun bruges til at beregne fejlen. Prompt og retrieval er beskrevet i [`experiment_rag/README.md`](experiment_rag/README.md).

## Resultater

`qwen:0.5b` blev målt 25. november 2026 og gav de samme tal igen 30. november. `qwen3.5:2b` blev målt 30. november 2026 med thinking slået fra. Begge med `bge-m3`, top-5, `temperature 0` og `seed 42`, og to kørsler af hver model gav samme tal. Fejlen er |forudsagt − faktisk|, og MAE er gennemsnittet over de seks testcases.

**Månedlig husleje i kr.** Absolut fejl i parentes. Fed er mindste fejl i rækken, og \* markerer en rigtig annonce.

| Testcase | Faktisk | Regression | 0,5B + RAG | 0,5B uden RAG | 2B + RAG | 2B uden RAG |
|:---|---:|---:|---:|---:|---:|---:|
| 31 m² | 9.300 | **9.178 (122)** | 8.400 (900) | 31 (9.269) | 8.550 (750) | 2.450 (6.850) |
| 60 m² | 13.600 | 13.210 (390) | **13.350 (250)** | 60 (13.540) | **13.350 (250)** | 12.500 (1.100) |
| 85 m²\* | 14.500 | 16.686 (2.186) | 19.850 (5.350) | 85 (14.415) | **16.475 (1.975)** | 12.000 (2.500) |
| 99 m² | 16.550 | 18.633 (2.083) | 19.995 (3.445) | 99 (16.451) | **17.650 (1.100)** | 12.500 (4.050) |
| 117 m²\* | 20.486 | **21.136 (650)** | 18.800 (1.686) | 117 (20.369) | 21.300 (814) | 2.850 (17.636) |
| 141 m² | 24.900 | **24.473 (427)** | 23.700 (1.200) | 141 (24.759) | 23.700 (1.200) | 28.500 (3.600) |
| **MAE** | | **976** | 2.138 | 16.467 | 1.015 | 5.956 |

Tallene stammer fra [`results.md`](results.md), som `compare.py` genererer ud fra alle kørsler. Opdatér tabellen her, hvis data, model eller prompt ændres.

## Diskussion

**Regressionen udjævner, den lille LLM kopierer.** Regressionen finder én linje gennem alle 294 træningsrækker (ca. 139 kr. pr. m² plus 4.868 kr.) og udjævner dermed støjen i de enkelte annoncer. `qwen:0.5b` svarede i alle seks testcases med præcis lejen fra ét af de hentede eksempler, fem gange eksempel #1. Den interpolerer ikke, men arver hele støjen fra det eksempel, den vælger. At de genererede rækker ser ud til at følge en lineær sammenhæng, giver regressionen en ekstra fordel.

**Den større model interpolerer.** `qwen3.5:2b` fik de samme eksempler, men kopierede kun, når testarealet stod præcist som eksempel #1 (31, 60 og 141 m²). Ellers lagde den sig mellem eksemplerne. Ved 99 m² svarede den 17.650 kr., mellem 98 m² (18.900 kr.) og 100 m² (16.700 kr.), og så bort fra de to eksempler på 49 m², som retrieval også hentede. Den slog regressionen ved 85 og 99 m² og fik en MAE på 1.015 kr. mod regressionens 976 kr. Forskellen på 39 kr. er for lille til at kåre en vinder på seks testcases. Et præcist match er ingen garanti: ved 141 m² kopierede begge modeller en leje, der afveg 1.200 kr. Modellerne adskiller sig i størrelse, generation (Qwen 1.5 mod 3.5) og kvantisering (2 mod 8 bit), så forsøget viser ikke, hvilken af delene der gør forskellen.

**Retrieval sammenligner tekst, ikke tal.** Embeddingmodellen læser »85 m²« som tekst. For 85 m² blev derfor også 35 og 155 m² hentet, og for 60 m² to eksempler på 156 m². Når det præcise areal fandtes i træningsdata, lå det øverst, og ved 60 m² slog begge modeller regressionen (250 mod 390 kr.). Ved 85 m² var top-1 derimod et dyrt eksempel på 88 m². `qwen:0.5b` kopierede det og fejlede med 5.350 kr., mens `qwen3.5:2b` svarede 16.475 kr. og fejlede med 1.975 kr. Figur 1 i [`experiment_rag/llm_rag.ipynb`](experiment_rag/llm_rag.ipynb) viser mønsteret.

**RAG er stadig afgørende.** Uden eksempler svarede `qwen:0.5b` med arealet som husleje (85 m² → 85 kr.) og fik en MAE på 16.467 kr. `qwen3.5:2b` gav beløb i den rigtige størrelsesorden, men ustabilt, fx 2.850 kr. for 117 m², og fik en MAE på 5.956 kr. Retrieval giver modellerne skalaen og noget konkret at vælge imellem, og den større model udnytter eksemplerne bedre.

**Hvornår hvad?** Selv når `qwen3.5:2b` kommer tæt på, er en specialiseret model at foretrække ved numerisk input med en stabil sammenhæng. Den kan forklares med to tal og svarer på mikrosekunder frem for sekunder. LLM + RAG giver mere mening ved ustruktureret input som annoncetekster, når svaret skal forklares i naturligt sprog, eller når der er få eksempler, men meget baggrundsviden.

**Begrænsninger og næste skridt.** Seks testcases giver en usikker MAE, 290 af 300 rækker er genererede med en endnu udokumenteret metode, og begge LLM'er er små (0,5B og 2B parametre). Kun én prompt og ét input er afprøvet, så beliggenhed, værelser og stand indgår ikke. `qwen3.5:2b` kan ræsonnere før svaret (thinking), men det er slået fra her. I en prøve med thinking slået til gav det første kald et tomt svar, så vi droppede det. De oplagte forbedringer er at hente eksempler efter afstand i areal frem for tekstlighed og at samle flere rigtige annoncer.

## Kør

Fra projektroden med `.venv` aktiveret (se [`regression/README.md`](regression/README.md#kør)) og Ollama startet (se [`ollama/README.md`](../ollama/README.md)). `qwen3.5:2b` og `bge-m3` hentes automatisk. Hent `qwen:0.5b` én gang med `docker compose exec ollama ollama pull qwen:0.5b-chat-v1.5-q2_K` i `ollama/`.

```bash
python experiments/regression/train_linear_regression.py
python -m experiments.experiment_rag.llm_rag_predict --llm qwen:0.5b-chat-v1.5-q2_K --label qwen0.5b
python -m experiments.experiment_rag.llm_rag_predict --llm qwen3.5:2b --no-think --label qwen3.5-2b
python experiments/compare.py
```

Regressionen gemmer `regression/predictions_regression.csv`. Hver LLM-kørsel gemmer `experiment_rag/predictions_llm_<label>.csv` og `retrieval_log_<label>.md`, og `compare.py` samler dem alle i `results.md`.

De to notebooks, [`regression/linear_regression.ipynb`](regression/linear_regression.ipynb) og [`experiment_rag/llm_rag.ipynb`](experiment_rag/llm_rag.ipynb), gennemgår de samme trin med tabeller og figurer. RAG-notebooken kører begge modeller og viser deres svar side om side.
