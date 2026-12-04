"""Testes do pipeline anti-leakage e CV 5-fold (DOD-03, DOD-04, RN-01..04, PT-04, PT-05)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_CONFIG
from src.data import load_dataset
from src.experiment import RESULT_COLUMNS, build_knn_pipeline, run_cv_sweep


def test_build_knn_pipeline_estrutura_e_parametros_fixos_dod_03_rn_01_rn_02() -> None:
    """DOD-03 / RN-01 / RN-02: Pipeline encapsula StandardScaler + KNN sem ajuste prévio."""
    pipeline = build_knn_pipeline(n_neighbors=5, config=DEFAULT_CONFIG)

    assert list(pipeline.named_steps.keys()) == ["scaler", "knn"]
    scaler = pipeline.named_steps["scaler"]
    knn = pipeline.named_steps["knn"]

    assert isinstance(scaler, StandardScaler)
    assert not hasattr(scaler, "mean_")
    assert isinstance(knn, KNeighborsClassifier)
    assert knn.n_neighbors == 5
    assert knn.weights == "uniform"
    assert knn.metric == "minkowski"
    assert knn.p == 2

    for bad_k in (0, -1, True):
        with pytest.raises(ValueError, match="CE-01"):
            build_knn_pipeline(n_neighbors=bad_k)  # type: ignore[arg-type]


def test_pipeline_anti_leakage_ajusta_scaler_apenas_no_fold_de_treino_dod_03_rn_02_pt_04() -> None:
    """DOD-03 / RN-02 / PT-04: StandardScaler ajusta média exclusivamente nos folds de treino."""
    dataset = load_dataset()
    X_before = dataset.X.copy()
    y_before = dataset.y.copy()

    cv = StratifiedKFold(
        n_splits=DEFAULT_CONFIG.n_splits,
        shuffle=True,
        random_state=DEFAULT_CONFIG.random_state,
    )
    pipeline = build_knn_pipeline(n_neighbors=5, config=DEFAULT_CONFIG)
    result = cross_validate(
        estimator=pipeline,
        X=dataset.X,
        y=dataset.y,
        cv=cv,
        scoring=DEFAULT_CONFIG.scoring,
        return_estimator=True,
    )

    global_mean = dataset.X.mean().to_numpy()
    splits = list(cv.split(dataset.X, dataset.y))
    assert len(result["estimator"]) == DEFAULT_CONFIG.n_splits

    for estimator, (train_idx, _) in zip(result["estimator"], splits, strict=True):
        fold_mean = dataset.X.iloc[train_idx].mean().to_numpy()
        scaler_mean = estimator.named_steps["scaler"].mean_
        assert np.allclose(scaler_mean, fold_mean)
        assert not np.allclose(scaler_mean, global_mean)

    _ = run_cv_sweep(dataset.X, dataset.y, DEFAULT_CONFIG)
    pd.testing.assert_frame_equal(dataset.X, X_before)
    pd.testing.assert_series_equal(dataset.y, y_before)


def test_run_cv_sweep_retorna_colunas_e_metricas_5fold_dod_04_rn_03_rn_04_fl_01() -> None:
    """DOD-04 / RN-03 / RN-04 / FL-01: retorna métricas 5-fold completas e coerentes por K."""
    dataset = load_dataset()
    df = run_cv_sweep(dataset.X, dataset.y, DEFAULT_CONFIG)

    assert list(df.columns) == list(RESULT_COLUMNS)
    assert tuple(df["k"]) == DEFAULT_CONFIG.k_values
    assert not df.isna().any().any()

    metric_cols = ["f1_val_mean", "precision_val_mean", "recall_val_mean", "f1_train_mean"]
    assert ((df[metric_cols] >= 0.0) & (df[metric_cols] <= 1.0)).all().all()
    assert (df["f1_val_std"] >= 0.0).all()

    f1_train_k1 = float(df.loc[df["k"] == 1, "f1_train_mean"].iloc[0])
    assert f1_train_k1 == pytest.approx(1.0)

    f1_val_max = float(df["f1_val_mean"].max())
    f1_val_k221 = float(df.loc[df["k"] == 221, "f1_val_mean"].iloc[0])
    assert f1_val_k221 < f1_val_max

    cv = StratifiedKFold(
        n_splits=DEFAULT_CONFIG.n_splits,
        shuffle=True,
        random_state=DEFAULT_CONFIG.random_state,
    )
    direct = cross_validate(
        estimator=build_knn_pipeline(n_neighbors=5, config=DEFAULT_CONFIG),
        X=dataset.X,
        y=dataset.y,
        cv=cv,
        scoring=DEFAULT_CONFIG.scoring,
        return_train_score=True,
    )
    row_k5 = df.loc[df["k"] == 5].iloc[0]
    assert float(row_k5["f1_val_mean"]) == pytest.approx(float(direct["test_f1"].mean()))
    assert float(row_k5["f1_val_std"]) == pytest.approx(float(direct["test_f1"].std()))
    assert float(row_k5["precision_val_mean"]) == pytest.approx(
        float(direct["test_precision"].mean())
    )
    assert float(row_k5["recall_val_mean"]) == pytest.approx(float(direct["test_recall"].mean()))
    assert float(row_k5["f1_train_mean"]) == pytest.approx(float(direct["train_f1"].mean()))


def test_run_cv_sweep_determinismo_random_state_42_pt_05() -> None:
    """PT-05: duas execuções com random_state=42 produzem DataFrames idênticos."""
    dataset = load_dataset()
    df_1 = run_cv_sweep(dataset.X, dataset.y, DEFAULT_CONFIG)
    df_2 = run_cv_sweep(dataset.X, dataset.y, DEFAULT_CONFIG)

    pd.testing.assert_frame_equal(df_1, df_2)


def test_run_cv_sweep_rejeita_entradas_invalidas_fl_02_cs_02() -> None:
    """FL-02 / CS-02 / CE-01: falha com ValueError em entradas incompatíveis ou K inválido."""
    dataset = load_dataset()

    with pytest.raises(ValueError, match="Entradas incompatíveis"):
        run_cv_sweep(dataset.X.iloc[:-1], dataset.y, DEFAULT_CONFIG)

    with pytest.raises(ValueError, match="CE-01"):
        run_cv_sweep(dataset.X.iloc[:50], dataset.y.iloc[:50], DEFAULT_CONFIG)
