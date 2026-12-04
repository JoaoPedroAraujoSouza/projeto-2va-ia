"""Orquestrador ponta a ponta e CLI do experimento KNN + Breast Cancer (DOD-06, FL-01)."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.analysis import (
    DEFAULT_RESULTS_CSV_PATH,
    ScenarioSummary,
    annotate_scenarios,
    save_metrics_csv,
    validate_output_csv_path,
)
from src.config import DEFAULT_CONFIG, ExperimentConfig, validate_config
from src.data import load_dataset
from src.experiment import run_cv_sweep


@dataclass(frozen=True)
class ExperimentRunResult:
    """Resultado consolidado da execução experimental (métricas, cenários e caminho do CSV)."""

    metrics_df: pd.DataFrame
    scenarios: ScenarioSummary
    csv_path: Path


def run_experiment(
    config: ExperimentConfig = DEFAULT_CONFIG,
    output_csv_path: Path | str = DEFAULT_RESULTS_CSV_PATH,
) -> ExperimentRunResult:
    """Executa o fluxo FL-01 validando entradas antes de rodar CV ou gravar arquivos (FL-02)."""
    validated_config = validate_config(config)
    target_csv = validate_output_csv_path(output_csv_path)

    dataset = load_dataset()
    validated_config = validate_config(validated_config, n_samples=len(dataset.X))

    cv_df = run_cv_sweep(dataset.X, dataset.y, config=validated_config)
    analyzed_df, scenarios = annotate_scenarios(cv_df)
    saved_csv = save_metrics_csv(analyzed_df, output_path=target_csv)

    return ExperimentRunResult(
        metrics_df=analyzed_df,
        scenarios=scenarios,
        csv_path=saved_csv,
    )


def format_experiment_report(result: ExperimentRunResult) -> str:
    """Formata a tabela de métricas 5-fold e o apontamento explícito dos 3 cenários (CS-01)."""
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

    overfit_row = df.loc[df["k"] == result.scenarios.overfitting_k].iloc[0]
    good_row = df.loc[df["k"] == result.scenarios.good_generalization_k].iloc[0]
    underfit_row = df.loc[df["k"] == result.scenarios.underfitting_k].iloc[0]
    overfit_gap = float(overfit_row["f1_train_mean"]) - float(overfit_row["f1_val_mean"])

    lines.extend(
        [
            separator,
            "Cenários identificados (RN-05):",
            (
                f"  - Overfitting       : K = {result.scenarios.overfitting_k} "
                f"(F1 Treino = {float(overfit_row['f1_train_mean']):.4f}, "
                f"F1 Val = {float(overfit_row['f1_val_mean']):.4f}, Gap = +{overfit_gap:.4f})"
            ),
            (
                f"  - Boa Generalização : K = {result.scenarios.good_generalization_k} "
                f"(F1 Val = {float(good_row['f1_val_mean']):.4f} "
                f"+/- {float(good_row['f1_val_std']):.4f}, "
                f"Precisão = {float(good_row['precision_val_mean']):.4f}, "
                f"Recall = {float(good_row['recall_val_mean']):.4f})"
            ),
            (
                f"  - Underfitting      : K = {result.scenarios.underfitting_k} "
                f"(F1 Treino = {float(underfit_row['f1_train_mean']):.4f}, "
                f"F1 Val = {float(underfit_row['f1_val_mean']):.4f})"
            ),
            f"Arquivo CSV salvo em: {result.csv_path.as_posix()}",
        ]
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Constrói o parser enxuto da linha de comando."""
    parser = argparse.ArgumentParser(
        prog="python -m src.run_experiment",
        description=(
            "Executa o experimento 5-fold CV do KNeighborsClassifier no dataset "
            "Breast Cancer Wisconsin e exporta as métricas para CSV."
        ),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_RESULTS_CSV_PATH,
        help="Caminho de saída do arquivo CSV de métricas (padrão: results/metricas_cv.csv).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI `python -m src.run_experiment`."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_experiment(config=DEFAULT_CONFIG, output_csv_path=args.output_csv)
    print(format_experiment_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
