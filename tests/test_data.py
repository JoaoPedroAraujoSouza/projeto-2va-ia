"""Testes de carga do dataset e validação de configuração (DOD-01, DOD-02, CE-01..03)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import data as data_module
from src.config import (
    BREAST_CANCER_N_SAMPLES,
    DEFAULT_CONFIG,
    DEFAULT_K_VALUES,
    ExperimentConfig,
    compute_min_train_fold_size,
    validate_config,
)
from src.data import BreastCancerDataset, load_dataset


def test_load_dataset_retorna_dimensoes_e_integridade_dod_01_fl_01() -> None:
    """DOD-01 / FL-01: load_dataset retorna 569x30, sem NaN/inf e metadados esperados."""
    dataset = load_dataset()
    X, y, feature_names, target_names = dataset

    assert isinstance(dataset, BreastCancerDataset)
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape == (569, 30)
    assert y.shape == (569,)
    assert not X.isna().any().any()
    assert not y.isna().any()
    assert np.isfinite(X.to_numpy()).all()
    assert len(feature_names) == 30
    assert tuple(X.columns) == feature_names
    assert target_names == ("malignant", "benign")
    assert y.value_counts().to_dict() == {1: 357, 0: 212}


def test_default_config_travada_gate_dod_dod_02() -> None:
    """DOD-02 / CE-01..03 / RN-01: DEFAULT_CONFIG reflete os parâmetros travados no GATE_DOD."""
    assert DEFAULT_CONFIG.k_values == DEFAULT_K_VALUES
    assert DEFAULT_CONFIG.k_values == (1, 3, 5, 11, 21, 41, 81, 141, 221)
    assert DEFAULT_CONFIG.n_splits == 5
    assert DEFAULT_CONFIG.random_state == 42
    assert DEFAULT_CONFIG.weights == "uniform"
    assert DEFAULT_CONFIG.metric == "minkowski"
    assert DEFAULT_CONFIG.p == 2
    assert DEFAULT_CONFIG.averaging == "macro"
    assert DEFAULT_CONFIG.scoring == {
        "f1": "f1_macro",
        "precision": "precision_macro",
        "recall": "recall_macro",
    }
    assert compute_min_train_fold_size(BREAST_CANCER_N_SAMPLES, 5) == 455


@pytest.mark.parametrize(
    ("k_values", "n_splits", "random_state", "averaging"),
    [
        ((1, 3, 5, 7, 9, 11, 13), 5, 42, "macro"),
        ([1, 3, 5, 7, 9, 11, 13, 15, 17, 19], 2, 0, "binary"),
    ],
)
def test_experiment_config_aceita_fronteiras_validas_ce_01_ce_02_ce_03(
    k_values: tuple[int, ...] | list[int],
    n_splits: int,
    random_state: int,
    averaging: str,
) -> None:
    """DOD-02 / CE-01..03: aceita 7 a 10 K únicos válidos, n_splits>=2 e random_state>=0."""
    config = ExperimentConfig(
        k_values=k_values,  # type: ignore[arg-type]
        n_splits=n_splits,
        random_state=random_state,
        averaging=averaging,
    )

    assert isinstance(config.k_values, tuple)
    assert 7 <= len(config.k_values) <= 10
    assert validate_config(config) is config
    if averaging == "binary":
        assert config.scoring == {"f1": "f1", "precision": "precision", "recall": "recall"}


@pytest.mark.parametrize(
    "bad_k_values",
    [
        (1, 3, 5, 11, 21, 41),
        (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21),
        (1, 3, 5, 11, 11, 41, 81),
        (0, 3, 5, 11, 21, 41, 81),
        (-3, 3, 5, 11, 21, 41, 81),
        (1, 3, 5, 11, 21, 41, 455),
        (1, 3, 5, 11, 21, 41, 569),
        (True, 3, 5, 11, 21, 41, 81),
        (1, 3.5, 5, 11, 21, 41, 81),
        "1234567",
        {1, 3, 5, 7, 9, 11, 13},
        {"a": 1},
        None,
    ],
)
def test_experiment_config_rejeita_k_values_invalidos_ce_01_fl_02_cs_02(
    bad_k_values: object,
) -> None:
    """CE-01 / FL-02 / CS-02: k_values fora das regras levanta ValueError descritivo."""
    with pytest.raises(ValueError, match="CE-01"):
        ExperimentConfig(k_values=bad_k_values)  # type: ignore[arg-type]


def test_validate_config_rejeita_k_maior_ou_igual_fold_em_n_samples_customizado_ce_01() -> None:
    """CE-01 / FL-02 / CS-02: valida limite superior de K usando n_samples real do dataset."""
    config = ExperimentConfig(k_values=(1, 3, 5, 11, 21, 41, 81), n_splits=5)
    with pytest.raises(ValueError, match="CE-01"):
        validate_config(config, n_samples=100)


def test_validate_config_rejeita_objeto_invalido_cs_02() -> None:
    """DOD-02 / CS-02: validate_config rejeita objetos que não sejam ExperimentConfig."""
    with pytest.raises(ValueError, match="ExperimentConfig"):
        validate_config("invalido")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_n_samples", [1, 0, -10, True, 10.5])
def test_compute_min_train_fold_size_rejeita_n_samples_invalido_cs_02(
    bad_n_samples: object,
) -> None:
    """DOD-02 / CS-02: compute_min_train_fold_size rejeita n_samples inválido."""
    with pytest.raises(ValueError, match="n_samples"):
        compute_min_train_fold_size(bad_n_samples, 5)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_n_splits", [1, 0, -2, True, 2.5])
def test_experiment_config_rejeita_n_splits_invalidos_ce_02_fl_02_cs_02(
    bad_n_splits: object,
) -> None:
    """CE-02 / FL-02 / CS-02: n_splits inválido levanta ValueError."""
    with pytest.raises(ValueError, match="CE-02"):
        ExperimentConfig(n_splits=bad_n_splits)  # type: ignore[arg-type]


def test_validate_config_rejeita_n_splits_maior_que_n_samples_ce_02() -> None:
    """CE-02 / FL-02 / CS-02: validate_config rejeita n_splits acima do total de amostras."""
    with pytest.raises(ValueError, match="CE-02"):
        validate_config(DEFAULT_CONFIG, n_samples=4)


@pytest.mark.parametrize("bad_random_state", [-1, False, True, None, "42"])
def test_experiment_config_rejeita_random_state_invalido_ce_03_fl_02_cs_02(
    bad_random_state: object,
) -> None:
    """CE-03 / FL-02 / CS-02: random_state negativo ou não inteiro levanta ValueError."""
    with pytest.raises(ValueError, match="CE-03"):
        ExperimentConfig(random_state=bad_random_state)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"weights": "distance"}, "RN-01"),
        ({"metric": "manhattan"}, "RN-01"),
        ({"p": 1}, "RN-01"),
        ({"p": True}, "RN-01"),
        ({"averaging": "weighted"}, "Averaging inválido"),
    ],
)
def test_experiment_config_rejeita_parametros_fixos_ou_averaging_rn_01_cs_02(
    kwargs: dict[str, object],
    pattern: str,
) -> None:
    """RN-01 / CS-02: bloqueia alteração de parâmetros fixos do KNN e averaging inválido."""
    with pytest.raises(ValueError, match=pattern):
        ExperimentConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("corruption", "expected_msg"),
    [
        ("nan_x", "NaN"),
        ("non_numeric_x", "numéricos"),
        ("inf_x", "não finitos"),
        ("bad_shape", "shape inesperado"),
        ("bad_columns", "colunas de X"),
        ("bad_classes", "classes inesperadas"),
    ],
)
def test_load_dataset_rejeita_dados_corrompidos_dod_01(
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
    expected_msg: str,
) -> None:
    """DOD-01 / CS-02: load_dataset falha com ValueError ao detectar violação de integridade."""
    real_bunch = data_module.load_breast_cancer(as_frame=True)

    def _corrupted_loader(*, as_frame: bool = True) -> object:
        assert as_frame is True
        data_copy = real_bunch.data.copy()
        target_copy = real_bunch.target.copy()
        if corruption == "nan_x":
            data_copy.iloc[0, 0] = np.nan
        elif corruption == "non_numeric_x":
            data_copy = data_copy.astype({data_copy.columns[0]: "object"})
            data_copy.iloc[0, 0] = "texto"
        elif corruption == "inf_x":
            data_copy.iloc[0, 0] = np.inf
        elif corruption == "bad_shape":
            data_copy = data_copy.iloc[:-1, :]
        elif corruption == "bad_columns":
            data_copy = data_copy.rename(columns={data_copy.columns[0]: "coluna_invalida"})
        elif corruption == "bad_classes":
            target_copy.iloc[0] = 2
        return SimpleNamespace(
            data=data_copy,
            target=target_copy,
            feature_names=real_bunch.feature_names,
            target_names=real_bunch.target_names,
        )

    monkeypatch.setattr(data_module, "load_breast_cancer", _corrupted_loader)
    with pytest.raises(ValueError, match=expected_msg):
        load_dataset()
