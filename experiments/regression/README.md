# Lejebolig · lineær regression

Første halvdel af sammenligningsøvelsen. Hele øvelsen, resultaterne og diskussionen står i [`../README.md`](../README.md).

Vi estimerer den annoncerede månedlige husleje i kroner ud fra lejlighedens areal i m². En række er én lejlighed.

## Data

`dataset.csv` har 300 rækker.

| Kolonne | Indhold |
| --- | --- |
| `area_m2` | **Input.** Areal i m² (26–156). |
| `monthly_rent_dkk` | **Target.** Annonceret månedlig husleje i kr. |
| `source_url` | Link til annoncen. Kun for rigtige rækker. |
| `data_type` | `real` (rigtig annonce) eller `synthetic` (genereret). |
| `split` | `train` eller `test`. |

**10 rigtige annoncer.** De første ti annoncer på [BoligPortals liste over lejligheder i København](https://www.boligportal.dk/lejligheder/k%C3%B8benhavn/) ved opslag 23. november 2026. Lejen er den annoncerede månedlige husleje. Særskilt aconto, depositum og forudbetalt husleje indgår ikke. Annoncer kan udløbe.

**290 genererede rækker.** De er lavet for at få flere datapunkter end ti. Opgaven tillader at generere data.

### Sådan er de genererede rækker lavet

Generatorscriptet [`generate_dataset.py`](generate_dataset.py) er rekonstrueret ud fra de eksisterende data og Git-versionerne af datasættet med 100 og 300 rækker. Den oprindelige generatorkode er ikke tilgængelig, men rekonstruktionen genskaber alle 300 rækker byte for byte, inklusive rækkefølge og den endelige train/test-opdeling.

1. Tilpas en lineær regression på de 8 rigtige træningsannoncer alene: husleje ≈ 4.800,94 + 139,6457 × areal.
2. Beregn residualerne (faktisk leje minus forudsagt leje) for de 8 træningsannoncer.
3. Generer arealer i intervallet 26–156 m² og vælg tilfældigt en af de 8 residualer. De to rigtige testarealer (85 og 117 m²) udelades fra de syntetiske observationer.
4. Beregn den syntetiske husleje som regressionslinjens forudsigelse plus den valgte residual. Afrund til nærmeste 50 kr. og afvis dubletter af (areal, husleje) blandt syntetiske rækker.
5. Generer først 90 rækker med seed 42 (72 train, 18 test) og derefter yderligere 200 med seed 300 (160 train, 40 test). Første batch anvender heltalstrækning med efterfølgende filtrering; anden batch trækker direkte fra de tilladte arealer.
6. Genskab den historiske rækkefølge og anvend den endelige opdeling på 294 træningsrækker og 6 testrækker. Rækkefølgen er dokumenteret i scriptet med de historiske rækkepositioner.

Verificer fra projektroden (Python 3.10+):

```bash
python experiments/regression/generate_dataset.py
```

Genskab datasættet i en separat fil uden at overskrive originalen:

```bash
python experiments/regression/generate_dataset.py --output experiments/regression/dataset_reconstructed.csv
```

De to rigtige testannoncers huslejer indgår ikke i den rekonstruerede generators regressionslinje eller residualer. De fire syntetiske testobservationer er dog genereret ud fra samme lineære model og residualfordeling som de syntetiske træningsobservationer. De er derfor ikke en uafhængig test af modellens generalisering til virkelige annoncer. Den lineære datagenerering giver regression en strukturel fordel, og resultaterne bør fortolkes med denne begrænsning.

## Train/test-split

Kolonnen `split` er den eneste kilde til delingen. Scriptet og notebooken læser den, og LLM + RAG-delen bruger den samme kolonne. Så får begge metoder de samme testinput, og testlejen bruges kun til at måle fejlen.

- **294 træningsrækker.**
- **6 testrækker:** de to rigtige testannoncer (85 og 117 m²) og fire genererede rækker på 31, 60, 99 og 141 m². De fire er valgt blandt de oprindelige testrækker som dem tættest på 30, 60, 100 og 140 m², så testen dækker hele arealspændet.

Oprindeligt var 60 rækker markeret som test. Opgaven siger, at "one or a few well-chosen test cases are sufficient" og "a small table of results". Derfor er de øvrige 54 flyttet til træning.

## Kør

Fra projektroden. Opret `.venv` første gang:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r experiments/requirements.txt
```

Script:

```bash
python experiments/regression/train_linear_regression.py
```

Det udskriver modellen, forudsigelserne og MAE og gemmer forudsigelserne i `predictions_regression.csv`. Filen bruges af `experiments/compare.py`.

Notebook:

```bash
jupyter notebook experiments/regression/linear_regression.ipynb
```

Kør cellerne fra toppen med **Shift+Enter**. Notebooken giver samme tal som scriptet, plus en tabel og en graf.

## Resultat

Modellen er `husleje ≈ 4.868 + 139,04 × areal`. MAE på de 6 testcases er 976 kr. Tabellen med regressionen og begge LLM'er står i [`../README.md`](../README.md#resultater).
