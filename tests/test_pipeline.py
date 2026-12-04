"""Testes essenciais do pipeline KNN + Breast Cancer (Projeto 2 · 2ª VA)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.analysis import ANALYSIS_COLUMNS, ScenarioSummary
from src.config import K_VALUES, N_SPLITS, RANDOM_STATE, SCORING, validate_k_values
from src.data import load_dataset
from src.experiment import build_knn_pipeline, run_cv_sweep
from src.run_experiment import format_experiment_report, run_experiment


def test_dataset_e_configuracao_validos() -> None:
    """Garante integridade do Breast Cancer (569x30) e validação da grade de K (7 a 10 valores)."""
    X, y = load_dataset()

    assert X.shape == (569, 30)
    assert y.shape == (569,)
    assert not X.isna().any().any()
    assert set(y.unique().tolist()) == {0, 1}
    assert 7 <= len(K_VALUES) <= 10
    assert validate_k_values(K_VALUES) == K_VALUES

    with pytest.raises(ValueError):
        validate_k_values((1, 3, 5))
    with pytest.raises(ValueError):
        validate_k_values((1, 1, 3, 5, 7, 9, 11))


def test_pipeline_evita_data_leakage() -> None:
    """Comprova que StandardScaler é ajustado apenas sobre os 4 folds de treino em cada split."""
    X, y = load_dataset()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    result = cross_validate(
        estimator=build_knn_pipeline(n_neighbors=3),
        X=X,
        y=y,
        cv=cv,
        scoring=SCORING,
        return_estimator=True,
    )

    global_mean = X.mean().to_numpy()
    for estimator, (train_idx, _) in zip(result["estimator"], cv.split(X, y), strict=True):
        fold_mean = X.iloc[train_idx].mean().to_numpy()
        scaler_mean = estimator.named_steps["scaler"].mean_
        assert np.allclose(scaler_mean, fold_mean)
        assert not np.allclose(scaler_mean, global_mean)


def test_cv_sweep_deterministico_e_completo() -> None:
    """Verifica reprodutibilidade com random_state=42 e comportamento esperado nos extremos."""
    X, y = load_dataset()

    df_1 = run_cv_sweep(X, y)
    df_2 = run_cv_sweep(X, y)

    pd.testing.assert_frame_equal(df_1, df_2)
    assert tuple(df_1["k"]) == K_VALUES
    assert float(df_1.loc[df_1["k"] == 1, "f1_train_mean"].iloc[0]) == pytest.approx(1.0)


def test_run_experiment_identifica_cenarios_e_exporta_csv(tmp_path: Path) -> None:
    """Valida execução ponta a ponta: 3 cenários identificados, CSV sem NaN e relatório."""
    output_csv = tmp_path / "metricas_cv.csv"
    result = run_experiment(output_csv_path=output_csv)

    assert result.scenarios == ScenarioSummary(
        overfitting_k=1,
        good_generalization_k=3,
        underfitting_k=221,
    )
    assert output_csv.is_file()

    loaded = pd.read_csv(output_csv, encoding="utf-8")
    assert tuple(loaded.columns) == ANALYSIS_COLUMNS
    assert not loaded.isna().any().any()
    pd.testing.assert_frame_equal(loaded, result.metrics_df)

    report = format_experiment_report(result)
    assert "Overfitting       : K = 1" in report
    assert "Boa Generalização : K = 3" in report
    assert "Underfitting      : K = 221" in report

    assert len(result.plot_paths) == 2
    for plot_path in result.plot_paths:
        assert plot_path.is_file()
        assert plot_path.stat().st_size > 0
