"""Execução ponta a ponta do experimento KNN + Breast Cancer (5-Fold CV)."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.analysis import (
    DEFAULT_RESULTS_CSV_PATH,
    ScenarioSummary,
    annotate_scenarios,
    save_metrics_csv,
)
from src.data import load_dataset
from src.experiment import run_cv_sweep
from src.plotting import generate_plots


@dataclass(frozen=True)
class ExperimentRunResult:
    """Resultado consolidado da execução experimental."""

    metrics_df: pd.DataFrame
    scenarios: ScenarioSummary
    csv_path: Path
    plot_paths: tuple[Path, Path]


def run_experiment(output_csv_path: Path = DEFAULT_RESULTS_CSV_PATH) -> ExperimentRunResult:
    """Carrega dados, executa 5-fold CV, identifica cenários, exporta CSV e gera gráficos."""
    X, y = load_dataset()
    cv_df = run_cv_sweep(X, y)
    analyzed_df, scenarios = annotate_scenarios(cv_df)
    saved_csv = save_metrics_csv(analyzed_df, output_path=output_csv_path)
    plot_paths = generate_plots(analyzed_df, output_dir=saved_csv.parent)
    return ExperimentRunResult(
        metrics_df=analyzed_df,
        scenarios=scenarios,
        csv_path=saved_csv,
        plot_paths=plot_paths,
    )


def format_experiment_report(result: ExperimentRunResult) -> str:
    """Formata a tabela de métricas e o resumo dos três cenários para exibição no terminal."""
    df = result.metrics_df
    header = (
        f"{'K':>5} | {'F1 Val':>8} | {'F1 Std':>8} | "
        f"{'Prec Val':>8} | {'Rec Val':>8} | {'F1 Train':>8} | Cenário"
    )
    separator = "-" * len(header)

    lines = [
        "Experimento KNN (n_neighbors) - Breast Cancer Wisconsin (5-Fold Stratified CV)",
        separator,
        header,
        separator,
    ]
    for row in df.to_dict(orient="records"):
        lines.append(
            f"{int(row['k']):>5d} | "
            f"{float(row['f1_val_mean']):>8.4f} | "
            f"{float(row['f1_val_std']):>8.4f} | "
            f"{float(row['precision_val_mean']):>8.4f} | "
            f"{float(row['recall_val_mean']):>8.4f} | "
            f"{float(row['f1_train_mean']):>8.4f} | "
            f"{row['cenario']}"
        )

    overfit = df.loc[df["k"] == result.scenarios.overfitting_k].iloc[0]
    good = df.loc[df["k"] == result.scenarios.good_generalization_k].iloc[0]
    underfit = df.loc[df["k"] == result.scenarios.underfitting_k].iloc[0]
    overfit_gap = float(overfit["f1_train_mean"]) - float(overfit["f1_val_mean"])

    lines.extend(
        [
            separator,
            "Cenários identificados:",
            (
                f"  - Overfitting       : K = {result.scenarios.overfitting_k} "
                f"(F1 Treino = {float(overfit['f1_train_mean']):.4f}, "
                f"F1 Val = {float(overfit['f1_val_mean']):.4f}, Gap = +{overfit_gap:.4f})"
            ),
            (
                f"  - Boa Generalização : K = {result.scenarios.good_generalization_k} "
                f"(F1 Val = {float(good['f1_val_mean']):.4f} "
                f"+/- {float(good['f1_val_std']):.4f}, "
                f"Precisão = {float(good['precision_val_mean']):.4f}, "
                f"Recall = {float(good['recall_val_mean']):.4f})"
            ),
            (
                f"  - Underfitting      : K = {result.scenarios.underfitting_k} "
                f"(F1 Treino = {float(underfit['f1_train_mean']):.4f}, "
                f"F1 Val = {float(underfit['f1_val_mean']):.4f})"
            ),
            f"Arquivo CSV salvo em: {result.csv_path.as_posix()}",
            *(f"Gráfico salvo em: {path.as_posix()}" for path in result.plot_paths),
        ]
    )
    return "\n".join(lines)


def main() -> int:
    """Ponto de entrada da CLI `python -m src.run_experiment`."""
    result = run_experiment()
    print(format_experiment_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
