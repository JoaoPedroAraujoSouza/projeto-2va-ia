"""Parâmetros fixos e validação da grade de K para o experimento KNN."""

from collections.abc import Sequence
from typing import Final

MIN_K_COUNT: Final[int] = 7
MAX_K_COUNT: Final[int] = 10

K_VALUES: Final[tuple[int, ...]] = (1, 3, 5, 11, 21, 41, 81, 141, 221)
N_SPLITS: Final[int] = 5
RANDOM_STATE: Final[int] = 42

KNN_PARAMS: Final[dict[str, str | int]] = {
    "weights": "uniform",
    "metric": "minkowski",
    "p": 2,
}

SCORING: Final[dict[str, str]] = {
    "f1": "f1_macro",
    "precision": "precision_macro",
    "recall": "recall_macro",
}


def validate_k_values(k_values: Sequence[int]) -> tuple[int, ...]:
    """Garante de 7 a 10 valores inteiros únicos e positivos para n_neighbors."""
    values = tuple(k_values)
    if not (MIN_K_COUNT <= len(values) <= MAX_K_COUNT):
        raise ValueError(
            f"k_values deve ter entre {MIN_K_COUNT} e {MAX_K_COUNT} valores "
            f"(recebido {len(values)})."
        )
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in values):
        raise ValueError(f"Todos os valores de K devem ser inteiros >= 1: {values!r}.")
    if len(set(values)) != len(values):
        raise ValueError(f"k_values não pode conter duplicatas: {values!r}.")
    return values
