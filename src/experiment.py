"""Motor experimental KNN com Pipeline anti-leakage e validação cruzada 5-fold estratificada."""

from typing import Final

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG, ExperimentConfig, validate_config

RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "k",
    "f1_val_mean",
    "f1_val_std",
    "precision_val_mean",
    "recall_val_mean",
    "f1_train_mean",
)


def _is_strict_int(value: object) -> bool:
    """Retorna True somente para int puro, rejeitando bool (subclasse de int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def build_knn_pipeline(
    n_neighbors: int,
    config: ExperimentConfig = DEFAULT_CONFIG,
) -> Pipeline:
    """Constrói Pipeline (StandardScaler + KNN) sem ajuste prévio (RN-01, RN-02)."""
    if not _is_strict_int(n_neighbors) or n_neighbors < 1:
        raise ValueError(
            f"CE-01 violado: n_neighbors inválido ({n_neighbors!r}); esperado inteiro >= 1."
        )

    validate_config(config)

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=config.weights,
                    metric=config.metric,
                    p=config.p,
                ),
            ),
        ]
    )


def run_cv_sweep(
    X: pd.DataFrame,
    y: pd.Series,
    config: ExperimentConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Executa 5-fold CV estratificada variando K e retorna métricas médias (RN-03, RN-04)."""
    if len(X) != len(y):
        raise ValueError(f"Entradas incompatíveis: len(X)={len(X)} difere de len(y)={len(y)}.")

    validated = validate_config(config, n_samples=len(X))
    cv = StratifiedKFold(
        n_splits=validated.n_splits,
        shuffle=True,
        random_state=validated.random_state,
    )

    rows: list[dict[str, float | int]] = []
    for k in validated.k_values:
        pipeline = build_knn_pipeline(n_neighbors=k, config=validated)
        scores = cross_validate(
            estimator=pipeline,
            X=X,
            y=y,
            cv=cv,
            scoring=validated.scoring,
            return_train_score=True,
        )
        rows.append(
            {
                "k": k,
                "f1_val_mean": float(scores["test_f1"].mean()),
                "f1_val_std": float(scores["test_f1"].std()),
                "precision_val_mean": float(scores["test_precision"].mean()),
                "recall_val_mean": float(scores["test_recall"].mean()),
                "f1_train_mean": float(scores["train_f1"].mean()),
            }
        )

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
