"""Identificação dos 3 cenários de generalização e exportação CSV (DOD-05, RN-05, CS-01)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.experiment import RESULT_COLUMNS

SCENARIO_OVERFITTING: Final[str] = "Overfitting"
SCENARIO_GOOD_GENERALIZATION: Final[str] = "Boa Generalização"
SCENARIO_UNDERFITTING: Final[str] = "Underfitting"
SCENARIO_INTERMEDIATE: Final[str] = "Intermediário"

VALID_SCENARIO_LABELS: Final[frozenset[str]] = frozenset(
    {
        SCENARIO_OVERFITTING,
        SCENARIO_GOOD_GENERALIZATION,
        SCENARIO_UNDERFITTING,
        SCENARIO_INTERMEDIATE,
    }
)

ANALYSIS_COLUMNS: Final[tuple[str, ...]] = (*RESULT_COLUMNS, "cenario")
DEFAULT_RESULTS_CSV_PATH: Final[Path] = Path("results") / "metricas_cv.csv"

_BOUNDED_METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "f1_val_mean",
    "precision_val_mean",
    "recall_val_mean",
    "f1_train_mean",
)


def _is_strict_int(value: object) -> bool:
    """Retorna True somente para int puro ou inteiro numpy, rejeitando bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class ScenarioSummary:
    """Valores exatos de K apontados para os três regimes do experimento (DOD-05, RN-05)."""

    overfitting_k: int
    good_generalization_k: int
    underfitting_k: int

    def __post_init__(self) -> None:
        ks = (self.overfitting_k, self.good_generalization_k, self.underfitting_k)
        if any(not _is_strict_int(k) or int(k) < 1 for k in ks):
            raise ValueError(
                f"RN-05 violado: os valores de K dos cenários devem ser inteiros >= 1 ({ks!r})."
            )
        if not (self.overfitting_k < self.good_generalization_k < self.underfitting_k):
            raise ValueError(
                "RN-05 violado: esperado ordenamento estrito "
                "overfitting_k < good_generalization_k < underfitting_k "
                f"(recebido {ks!r})."
            )


def _validate_results_df(results_df: pd.DataFrame) -> pd.DataFrame:
    """Valida schema, tipos e limites numéricos do DataFrame de CV antes da análise."""
    if not isinstance(results_df, pd.DataFrame):
        raise ValueError("CS-02: entrada inválida; esperado um pandas.DataFrame.")

    if tuple(results_df.columns) != RESULT_COLUMNS:
        raise ValueError(
            f"CS-02: colunas inesperadas em results_df ({tuple(results_df.columns)!r}); "
            f"esperado {RESULT_COLUMNS!r}."
        )

    if len(results_df) < 3:
        raise ValueError(
            f"RN-05 violado: são necessárias ao menos 3 linhas de K para separar os 3 cenários "
            f"(recebido {len(results_df)})."
        )

    if results_df.isna().any().any():
        raise ValueError("CS-02: results_df contém valores ausentes (NaN).")

    raw_k_values = results_df["k"].tolist()
    if any(not _is_strict_int(k) or int(k) < 1 for k in raw_k_values):
        raise ValueError(
            f"CE-01 violado: coluna 'k' deve conter apenas inteiros >= 1 ({raw_k_values!r})."
        )

    k_ints = [int(k) for k in raw_k_values]
    if len(set(k_ints)) != len(k_ints):
        raise ValueError(f"CE-01 violado: coluna 'k' contém valores duplicados ({k_ints!r}).")

    numeric_cols = [col for col in RESULT_COLUMNS if col != "k"]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(results_df[col].dtype):
            raise ValueError(f"CS-02: coluna {col!r} deve ser numérica.")

    numeric_matrix = results_df[numeric_cols].to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError("CS-02: results_df contém valores não finitos (inf/-inf).")

    bounded = results_df[list(_BOUNDED_METRIC_COLUMNS)]
    if not ((bounded >= 0.0) & (bounded <= 1.0)).all().all():
        raise ValueError("CS-02: métricas médias fora do intervalo válido [0.0, 1.0].")

    if not (results_df["f1_val_std"] >= 0.0).all():
        raise ValueError("CS-02: coluna 'f1_val_std' não pode conter valores negativos.")

    cleaned = results_df.copy()
    cleaned["k"] = k_ints
    return cleaned.sort_values("k", kind="mergesort").reset_index(drop=True)


def identify_scenarios(results_df: pd.DataFrame) -> ScenarioSummary:
    """Identifica K exato de Overfitting, Boa Generalização e Underfitting pelas métricas."""
    df = _validate_results_df(results_df)

    # 1. Boa Generalização: maior F1 de validação (desempate: menor std, menor gap, menor K).
    best_row = max(
        df.to_dict(orient="records"),
        key=lambda r: (
            float(r["f1_val_mean"]),
            -float(r["f1_val_std"]),
            -abs(float(r["f1_train_mean"]) - float(r["f1_val_mean"])),
            -int(r["k"]),
        ),
    )
    good_k = int(best_row["k"])
    good_f1_val = float(best_row["f1_val_mean"])
    good_f1_train = float(best_row["f1_train_mean"])

    low_k_rows = [r for r in df.to_dict(orient="records") if int(r["k"]) < good_k]
    high_k_rows = [r for r in df.to_dict(orient="records") if int(r["k"]) > good_k]

    if not low_k_rows or not high_k_rows:
        raise ValueError(
            "RN-05 violado: o pico de generalização ocorreu na extremidade da grade "
            f"(K={good_k}), impedindo separar Overfitting (K < {good_k}) e "
            f"Underfitting (K > {good_k})."
        )

    # 2. Overfitting (região K < K_bom): maior gap positivo treino-validação.
    overfit_row = max(
        low_k_rows,
        key=lambda r: (
            float(r["f1_train_mean"]) - float(r["f1_val_mean"]),
            float(r["f1_train_mean"]),
            -float(r["f1_val_mean"]),
            -int(r["k"]),
        ),
    )
    overfit_k = int(overfit_row["k"])
    overfit_gap = float(overfit_row["f1_train_mean"]) - float(overfit_row["f1_val_mean"])
    overfit_f1_val = float(overfit_row["f1_val_mean"])

    if overfit_gap <= 0.0 or overfit_f1_val >= good_f1_val:
        raise ValueError(
            "RN-05 violado: nenhum K < K_bom apresentou assinatura de Overfitting "
            "(gap treino-validação positivo com F1 de validação inferior ao ótimo)."
        )

    # 3. Underfitting (região K > K_bom): menor F1 de validação com queda simultânea no treino.
    underfit_row = min(
        high_k_rows,
        key=lambda r: (
            float(r["f1_val_mean"]),
            float(r["f1_train_mean"]),
            -int(r["k"]),
        ),
    )
    underfit_k = int(underfit_row["k"])
    underfit_f1_val = float(underfit_row["f1_val_mean"])
    underfit_f1_train = float(underfit_row["f1_train_mean"])

    if underfit_f1_val >= good_f1_val or underfit_f1_train >= good_f1_train:
        raise ValueError(
            "RN-05 violado: nenhum K > K_bom apresentou assinatura de Underfitting "
            "(queda simultânea de F1 em treino e validação frente à Boa Generalização)."
        )

    return ScenarioSummary(
        overfitting_k=overfit_k,
        good_generalization_k=good_k,
        underfitting_k=underfit_k,
    )


def annotate_scenarios(results_df: pd.DataFrame) -> tuple[pd.DataFrame, ScenarioSummary]:
    """Adiciona a coluna 'cenario' destacando os 3 valores exatos de K e retorna o resumo."""
    df = _validate_results_df(results_df)
    summary = identify_scenarios(df)

    scenario_by_k = {
        summary.overfitting_k: SCENARIO_OVERFITTING,
        summary.good_generalization_k: SCENARIO_GOOD_GENERALIZATION,
        summary.underfitting_k: SCENARIO_UNDERFITTING,
    }
    df["cenario"] = [scenario_by_k.get(int(k), SCENARIO_INTERMEDIATE) for k in df["k"]]
    return df.loc[:, list(ANALYSIS_COLUMNS)], summary


def validate_output_csv_path(output_path: Path | str) -> Path:
    """Valida o caminho de destino do CSV antes da execução ou escrita (FL-02)."""
    if isinstance(output_path, str):
        if not output_path.strip():
            raise ValueError("CS-02: caminho do CSV não pode ser vazio.")
        path = Path(output_path)
    elif isinstance(output_path, Path):
        path = output_path
    else:
        raise ValueError("CS-02: output_path deve ser Path ou str.")

    if path.exists() and path.is_dir():
        raise ValueError(f"CS-02: output_path aponta para um diretório existente ({path}).")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"CS-02: output_path deve ter extensão '.csv' (recebido {path}).")

    return path


def _validate_analyzed_df(analyzed_df: pd.DataFrame) -> pd.DataFrame:
    """Valida um DataFrame já anotado com a coluna 'cenario' antes de persistir em disco."""
    if not isinstance(analyzed_df, pd.DataFrame):
        raise ValueError("CS-02: analyzed_df inválido; esperado um pandas.DataFrame.")

    if tuple(analyzed_df.columns) != ANALYSIS_COLUMNS:
        raise ValueError(
            f"CS-02: colunas inesperadas em analyzed_df ({tuple(analyzed_df.columns)!r}); "
            f"esperado {ANALYSIS_COLUMNS!r}."
        )

    if analyzed_df["cenario"].isna().any():
        raise ValueError("CS-02: coluna 'cenario' contém valores ausentes (NaN).")

    base_validated = _validate_results_df(analyzed_df.loc[:, list(RESULT_COLUMNS)])
    merged = analyzed_df.copy()
    merged["k"] = [int(k) for k in merged["k"].tolist()]
    merged = merged.sort_values("k", kind="mergesort").reset_index(drop=True)

    labels = merged["cenario"].tolist()
    if any(not isinstance(lbl, str) or lbl not in VALID_SCENARIO_LABELS for lbl in labels):
        raise ValueError(f"CS-02: rótulos inválidos na coluna 'cenario' ({labels!r}).")

    overfit_ks = merged.loc[merged["cenario"] == SCENARIO_OVERFITTING, "k"].tolist()
    good_ks = merged.loc[merged["cenario"] == SCENARIO_GOOD_GENERALIZATION, "k"].tolist()
    underfit_ks = merged.loc[merged["cenario"] == SCENARIO_UNDERFITTING, "k"].tolist()

    if len(overfit_ks) != 1 or len(good_ks) != 1 or len(underfit_ks) != 1:
        raise ValueError(
            "RN-05 violado: analyzed_df deve conter exatamente 1 K para cada um dos "
            "3 cenários principais (Overfitting, Boa Generalização e Underfitting)."
        )

    _ = ScenarioSummary(
        overfitting_k=int(overfit_ks[0]),
        good_generalization_k=int(good_ks[0]),
        underfitting_k=int(underfit_ks[0]),
    )
    merged.loc[:, list(RESULT_COLUMNS)] = base_validated
    return merged.loc[:, list(ANALYSIS_COLUMNS)]


def save_metrics_csv(
    analyzed_df: pd.DataFrame,
    output_path: Path | str = DEFAULT_RESULTS_CSV_PATH,
) -> Path:
    """Persiste as métricas e cenários em CSV UTF-8 sem gerar arquivo parcial em erro (CS-01)."""
    path = validate_output_csv_path(output_path)
    validated_df = _validate_analyzed_df(analyzed_df)

    path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(path, index=False, encoding="utf-8")
    return path
