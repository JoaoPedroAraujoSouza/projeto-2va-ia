"""Configuração central e validação de parâmetros do experimento KNN (Projeto 2)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

BREAST_CANCER_N_SAMPLES: Final[int] = 569
MIN_K_COUNT: Final[int] = 7
MAX_K_COUNT: Final[int] = 10

DEFAULT_K_VALUES: Final[tuple[int, ...]] = (1, 3, 5, 11, 21, 41, 81, 141, 221)
DEFAULT_N_SPLITS: Final[int] = 5
DEFAULT_RANDOM_STATE: Final[int] = 42
FIXED_WEIGHTS: Final[str] = "uniform"
FIXED_METRIC: Final[str] = "minkowski"
FIXED_P: Final[int] = 2
DEFAULT_AVERAGING: Final[str] = "macro"
VALID_AVERAGING: Final[tuple[str, ...]] = ("macro", "binary")


def _is_strict_int(value: object) -> bool:
    """Retorna True somente para int puro, rejeitando bool (subclasse de int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def compute_min_train_fold_size(n_samples: int, n_splits: int) -> int:
    """Calcula o menor tamanho possível do conjunto de treino por fold em CV estratificada."""
    if not _is_strict_int(n_samples) or n_samples < 2:
        raise ValueError(f"n_samples inválido ({n_samples!r}): esperado inteiro >= 2.")
    if not _is_strict_int(n_splits) or n_splits < 2 or n_splits > n_samples:
        raise ValueError(
            f"CE-02 violado: n_splits inválido ({n_splits!r}); "
            f"esperado inteiro entre 2 e n_samples ({n_samples})."
        )
    # Em K-Fold estratificado, o maior fold de validação tem ceil(n_samples / n_splits) amostras.
    max_val_fold_size = (n_samples + n_splits - 1) // n_splits
    return n_samples - max_val_fold_size


@dataclass(frozen=True)
class ExperimentConfig:
    """Parâmetros travados e validados no GATE_DOD para o experimento KNN + Breast Cancer."""

    k_values: tuple[int, ...] = DEFAULT_K_VALUES
    n_splits: int = DEFAULT_N_SPLITS
    random_state: int = DEFAULT_RANDOM_STATE
    weights: str = FIXED_WEIGHTS
    metric: str = FIXED_METRIC
    p: int = FIXED_P
    averaging: str = DEFAULT_AVERAGING

    def __post_init__(self) -> None:
        raw_k = self.k_values
        if isinstance(raw_k, (str, bytes, bytearray)) or not isinstance(raw_k, Sequence):
            raise ValueError(
                "CE-01 violado: k_values deve ser uma sequência de inteiros (tupla ou lista)."
            )
        object.__setattr__(self, "k_values", tuple(raw_k))
        validate_config(self)

    @property
    def scoring(self) -> dict[str, str]:
        """Mapeamento de métricas para o cross_validate conforme estratégia de averaging."""
        if self.averaging == "macro":
            return {
                "f1": "f1_macro",
                "precision": "precision_macro",
                "recall": "recall_macro",
            }
        return {
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
        }


def validate_config(
    config: ExperimentConfig,
    n_samples: int = BREAST_CANCER_N_SAMPLES,
) -> ExperimentConfig:
    """Valida todos os contratos de entrada (CE-01..03) e hiperparâmetros fixos (RN-01)."""
    if not isinstance(config, ExperimentConfig):
        raise ValueError("Configuração inválida: esperado objeto ExperimentConfig.")

    min_train_fold = compute_min_train_fold_size(n_samples=n_samples, n_splits=config.n_splits)

    if not _is_strict_int(config.random_state) or config.random_state < 0:
        raise ValueError(
            f"CE-03 violado: random_state inválido ({config.random_state!r}); "
            "esperado inteiro >= 0."
        )

    k_values = config.k_values
    if not isinstance(k_values, tuple):
        raise ValueError("CE-01 violado: k_values deve ser uma tupla de inteiros.")

    if not (MIN_K_COUNT <= len(k_values) <= MAX_K_COUNT):
        raise ValueError(
            f"CE-01 violado: k_values deve conter entre {MIN_K_COUNT} e {MAX_K_COUNT} "
            f"valores (recebido {len(k_values)})."
        )

    if any(not _is_strict_int(k) for k in k_values):
        raise ValueError(
            "CE-01 violado: todos os valores de k_values devem ser inteiros estritos: "
            f"{k_values!r}."
        )

    if len(set(k_values)) != len(k_values):
        raise ValueError(
            f"CE-01 violado: k_values não pode conter valores duplicados: {k_values!r}."
        )

    invalid_k = [k for k in k_values if k < 1 or k >= min_train_fold]
    if invalid_k:
        raise ValueError(
            f"CE-01 violado: valores de K fora do intervalo válido [1, {min_train_fold}): "
            f"{invalid_k!r}."
        )

    if config.weights != FIXED_WEIGHTS:
        raise ValueError(
            f"RN-01 violado: weights fixado em {FIXED_WEIGHTS!r} (recebido {config.weights!r})."
        )

    if config.metric != FIXED_METRIC:
        raise ValueError(
            f"RN-01 violado: metric fixada em {FIXED_METRIC!r} (recebido {config.metric!r})."
        )

    if not _is_strict_int(config.p) or config.p != FIXED_P:
        raise ValueError(f"RN-01 violado: p fixado em {FIXED_P!r} (recebido {config.p!r}).")

    if config.averaging not in VALID_AVERAGING:
        raise ValueError(
            f"Averaging inválido ({config.averaging!r}); esperado um de {VALID_AVERAGING!r}."
        )

    return config


DEFAULT_CONFIG: Final[ExperimentConfig] = ExperimentConfig()
