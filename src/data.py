"""Carga e validação de integridade do dataset Breast Cancer Wisconsin."""

from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

EXPECTED_N_SAMPLES: Final[int] = 569
EXPECTED_N_FEATURES: Final[int] = 30
EXPECTED_TARGET_NAMES: Final[tuple[str, ...]] = ("malignant", "benign")


class BreastCancerDataset(NamedTuple):
    """Estrutura tipada para os dados de entrada, rótulos e metadados do dataset."""

    X: pd.DataFrame
    y: pd.Series
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]


def load_dataset() -> BreastCancerDataset:
    """Carrega o dataset Breast Cancer Wisconsin e valida dimensões e integridade numérica."""
    bunch = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = bunch.data.copy()
    y: pd.Series = bunch.target.copy()
    feature_names = tuple(str(name) for name in bunch.feature_names)
    target_names = tuple(str(name) for name in bunch.target_names)

    if X.shape != (EXPECTED_N_SAMPLES, EXPECTED_N_FEATURES):
        raise ValueError(
            f"DOD-01 violado: shape inesperado para X: {X.shape}; "
            f"esperado ({EXPECTED_N_SAMPLES}, {EXPECTED_N_FEATURES})."
        )

    if y.shape != (EXPECTED_N_SAMPLES,):
        raise ValueError(
            f"DOD-01 violado: shape inesperado para y: {y.shape}; esperado ({EXPECTED_N_SAMPLES},)."
        )

    if X.isna().any().any() or y.isna().any():
        raise ValueError("DOD-01 violado: o dataset contém valores ausentes (NaN).")

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("DOD-01 violado: todos os atributos de X devem ser numéricos.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("DOD-01 violado: X contém valores não finitos (inf/-inf).")

    if len(feature_names) != EXPECTED_N_FEATURES:
        raise ValueError(
            f"DOD-01 violado: quantidade de feature_names ({len(feature_names)}) "
            f"difere de {EXPECTED_N_FEATURES}."
        )

    if tuple(str(col) for col in X.columns) != feature_names:
        raise ValueError("DOD-01 violado: colunas de X divergem de feature_names.")

    if target_names != EXPECTED_TARGET_NAMES:
        raise ValueError(
            f"DOD-01 violado: target_names inesperado ({target_names!r}); "
            f"esperado {EXPECTED_TARGET_NAMES!r}."
        )

    if set(y.unique().tolist()) != {0, 1}:
        raise ValueError(
            f"DOD-01 violado: classes inesperadas em y ({sorted(y.unique().tolist())}); "
            "esperado [0, 1]."
        )

    return BreastCancerDataset(
        X=X,
        y=y,
        feature_names=feature_names,
        target_names=target_names,
    )
