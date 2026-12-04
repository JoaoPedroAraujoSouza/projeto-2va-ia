"""Carga do dataset Breast Cancer Wisconsin (Diagnostic)."""

import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Retorna atributos (X) e rótulos (y) do Breast Cancer Wisconsin (569 x 30)."""
    bunch = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = bunch.data.copy()
    y: pd.Series = bunch.target.copy()
    return X, y
