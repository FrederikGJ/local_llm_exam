"""Compare linear regression and the local LLM + RAG on the same test cases.

Reads the actual rents from the test rows in regression/dataset.csv, the regression predictions from
regression/predictions_regression.csv and one experiment_rag/predictions_llm_<label>.csv per LLM run.
Prints a results table with absolute errors and MAE, and saves it as results.md.

Run from the project root after the experiments:  python experiments/compare.py
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.md"
LLM_DIR = HERE / "experiment_rag"
PREFIX = "predictions_llm_"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def kroner(amount: float) -> str:
    return f"{amount:,.0f}".replace(",", ".") + " kr."


def by_area(rows: list[dict[str, str]], column: str, areas: set[str], source: Path) -> dict[str, float]:
    found = {row["area_m2"]: float(row[column]) for row in rows}
    if set(found) != areas:
        raise SystemExit(f"Testrækkerne i {source.name} passer ikke med dataset.csv. Kør eksperimentet igen.")
    return found


def main() -> None:
    test = [row for row in read_csv(HERE / "regression" / "dataset.csv") if row["split"] == "test"]
    areas = {row["area_m2"] for row in test}
    regression_file = HERE / "regression" / "predictions_regression.csv"
    methods = {"Regression": by_area(read_csv(regression_file), "predicted_rent_dkk", areas, regression_file)}

    runs = sorted(LLM_DIR.glob(f"{PREFIX}*.csv"), key=lambda path: path.stem)
    if not runs:
        raise SystemExit(f"Ingen {PREFIX}*.csv i {LLM_DIR.name}/. Kør llm_rag_predict først.")
    for path in runs:
        label = path.stem.removeprefix(PREFIX)
        rows = read_csv(path)
        methods[f"{label} + RAG"] = by_area(rows, "llm_rag_rent_dkk", areas, path)
        methods[f"{label} uden RAG"] = by_area(rows, "llm_no_rag_rent_dkk", areas, path)

    actual = {row["area_m2"]: float(row["monthly_rent_dkk"]) for row in test}
    errors = {name: {area: abs(predicted[area] - actual[area]) for area in areas} for name, predicted in methods.items()}
    mae = {name: sum(error.values()) / len(areas) for name, error in errors.items()}

    lines = [
        "| Areal | Type | Faktisk | " + " | ".join(methods) + " |",
        "|---:|---|---:|" + "---:|" * len(methods),
    ]
    for row in sorted(test, key=lambda row: float(row["area_m2"])):
        area = row["area_m2"]
        best = min(error[area] for error in errors.values())
        cells = [f"{area} m²", "rigtig" if row["data_type"] == "real" else "genereret", kroner(actual[area])]
        for name, predicted in methods.items():
            cell = f"{kroner(predicted[area])} ({kroner(errors[name][area])})"
            cells.append(f"**{cell}**" if errors[name][area] == best else cell)
        lines.append("| " + " | ".join(cells) + " |")
    best_mae = min(mae.values())
    lines.append("| **MAE** | | | " + " | ".join(
        f"**{kroner(value)}**" if value == best_mae else kroner(value) for value in mae.values()
    ) + " |")

    table = "\n".join(lines)
    print(table)
    run_list = "\n".join(
        f"- `{path.stem.removeprefix(PREFIX)}`: model og svar i "
        f"[`retrieval_log_{path.stem.removeprefix(PREFIX)}.md`](experiment_rag/retrieval_log_{path.stem.removeprefix(PREFIX)}.md)"
        for path in runs
    )
    RESULTS.write_text(
        "# Resultater · regression vs. lokal LLM + RAG\n\n"
        "Genereres af `python experiments/compare.py`. Overskriv ikke i hånden.\n\n"
        f"Hver celle er forudsagt husleje med fejlen |forudsagt − faktisk| i parentes. Fed er mindste fejl i rækken. "
        f"MAE er gennemsnittet af fejlene over de {len(test)} testcases.\n\n"
        f"LLM-kørsler:\n\n{run_list}\n\n"
        f"{table}\n",
        encoding="utf-8",
    )
    print(f"\nGemt i {RESULTS.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
