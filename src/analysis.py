"""Identificação dos cenários de generalização e exportação das métricas em CSV."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from src.experiment import RESULT_COLUMNS

SCENARIO_OVERFITTING: Final[str] = "Overfitting"
SCENARIO_GOOD_GENERALIZATION: Final[str] = "Boa Generalização"
SCENARIO_UNDERFITTING: Final[str] = "Underfitting"
SCENARIO_INTERMEDIATE: Final[str] = "Intermediário"

ANALYSIS_COLUMNS: Final[tuple[str, ...]] = (*RESULT_COLUMNS, "cenario")
DEFAULT_RESULTS_CSV_PATH: Final[Path] = Path("results") / "metricas_cv.csv"


@dataclass(frozen=True)
class ScenarioSummary:
    """Valores exatos de K correspondentes a cada regime observado."""

    overfitting_k: int
    good_generalization_k: int
    underfitting_k: int


def identify_scenarios(results_df: pd.DataFrame) -> ScenarioSummary:
    """Identifica os valores de K para Overfitting, Boa Generalização e Underfitting."""
    df = results_df.sort_values("k", kind="mergesort").reset_index(drop=True)
    records = df.to_dict(orient="records")

    # Boa Generalização: maior F1 médio em validação (desempate por menor std e menor K).
    best_row = max(
        records,
        key=lambda r: (float(r["f1_val_mean"]), -float(r["f1_val_std"]), -int(r["k"])),
    )
    good_k = int(best_row["k"])

    low_k_rows = [r for r in records if int(r["k"]) < good_k]
    high_k_rows = [r for r in records if int(r["k"]) > good_k]
    if not low_k_rows or not high_k_rows:
        raise ValueError(
            f"Pico de validação em K={good_k} não permite separar Overfitting e Underfitting."
        )

    # Overfitting (K < K_bom): maior gap positivo entre F1 de treino e F1 de validação.
    overfit_row = max(
        low_k_rows,
        key=lambda r: (float(r["f1_train_mean"]) - float(r["f1_val_mean"]), -int(r["k"])),
    )
    # Underfitting (K > K_bom): menor F1 de validação com queda simultânea no treino.
    underfit_row = min(
        high_k_rows,
        key=lambda r: (float(r["f1_val_mean"]), float(r["f1_train_mean"]), -int(r["k"])),
    )

    return ScenarioSummary(
        overfitting_k=int(overfit_row["k"]),
        good_generalization_k=good_k,
        underfitting_k=int(underfit_row["k"]),
    )


def annotate_scenarios(results_df: pd.DataFrame) -> tuple[pd.DataFrame, ScenarioSummary]:
    """Adiciona a coluna 'cenario' ao DataFrame ordenado por K e retorna o resumo."""
    df = results_df.sort_values("k", kind="mergesort").reset_index(drop=True)
    summary = identify_scenarios(df)

    labels_by_k = {
        summary.overfitting_k: SCENARIO_OVERFITTING,
        summary.good_generalization_k: SCENARIO_GOOD_GENERALIZATION,
        summary.underfitting_k: SCENARIO_UNDERFITTING,
    }
    df["cenario"] = [labels_by_k.get(int(k), SCENARIO_INTERMEDIATE) for k in df["k"]]
    return df.loc[:, list(ANALYSIS_COLUMNS)], summary


def save_metrics_csv(
    analyzed_df: pd.DataFrame,
    output_path: Path = DEFAULT_RESULTS_CSV_PATH,
) -> Path:
    """Salva a tabela consolidada de métricas em UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    analyzed_df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
