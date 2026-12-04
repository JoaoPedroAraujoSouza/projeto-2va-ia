"""Pipeline KNN anti-leakage e validação cruzada 5-fold estratificada."""

from collections.abc import Sequence
from typing import Final

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import K_VALUES, KNN_PARAMS, N_SPLITS, RANDOM_STATE, SCORING, validate_k_values

RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "k",
    "f1_val_mean",
    "f1_val_std",
    "precision_val_mean",
    "recall_val_mean",
    "f1_train_mean",
)


def build_knn_pipeline(n_neighbors: int) -> Pipeline:
    """Encapsula StandardScaler + KNeighborsClassifier para evitar data leakage por fold."""
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, int) or n_neighbors < 1:
        raise ValueError(f"n_neighbors inválido ({n_neighbors!r}); esperado inteiro >= 1.")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, **KNN_PARAMS)),
        ]
    )


def run_cv_sweep(
    X: pd.DataFrame,
    y: pd.Series,
    k_values: Sequence[int] = K_VALUES,
) -> pd.DataFrame:
    """Executa 5-fold CV estratificada variando K e retorna métricas médias por valor de K."""
    if len(X) != len(y):
        raise ValueError(f"Entradas incompatíveis: len(X)={len(X)} != len(y)={len(y)}.")

    validated_k = validate_k_values(k_values)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    rows: list[dict[str, float | int]] = []
    for k in validated_k:
        scores = cross_validate(
            estimator=build_knn_pipeline(n_neighbors=k),
            X=X,
            y=y,
            cv=cv,
            scoring=SCORING,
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
