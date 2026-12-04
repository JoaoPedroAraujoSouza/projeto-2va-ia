"""Testes da análise dos 3 cenários, persistência CSV e CLI (DOD-05, DOD-06, RN-05, CS-01..02)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    ANALYSIS_COLUMNS,
    SCENARIO_GOOD_GENERALIZATION,
    SCENARIO_INTERMEDIATE,
    SCENARIO_OVERFITTING,
    SCENARIO_UNDERFITTING,
    ScenarioSummary,
    annotate_scenarios,
    identify_scenarios,
    save_metrics_csv,
)
from src.config import DEFAULT_CONFIG
from src.experiment import RESULT_COLUMNS
from src.run_experiment import format_experiment_report, main, run_experiment


def _make_synthetic_cv_df() -> pd.DataFrame:
    """Cria uma curva sintética controlada cobrindo Overfitting, Ótimo e Underfitting."""
    rows = [
        # Desordenado propositalmente para testar ordenação por K e imutabilidade
        {
            "k": 11,
            "f1_val_mean": 0.940,
            "f1_val_std": 0.015,
            "precision_val_mean": 0.945,
            "recall_val_mean": 0.936,
            "f1_train_mean": 0.955,
        },
        {
            "k": 1,
            "f1_val_mean": 0.930,
            "f1_val_std": 0.025,
            "precision_val_mean": 0.935,
            "recall_val_mean": 0.926,
            "f1_train_mean": 1.000,
        },
        {
            "k": 51,
            "f1_val_mean": 0.850,
            "f1_val_std": 0.032,
            "precision_val_mean": 0.890,
            "recall_val_mean": 0.820,
            "f1_train_mean": 0.855,
        },
        {
            "k": 5,
            "f1_val_mean": 0.965,
            "f1_val_std": 0.014,
            "precision_val_mean": 0.970,
            "recall_val_mean": 0.960,
            "f1_train_mean": 0.978,
        },
        {
            "k": 3,
            "f1_val_mean": 0.950,
            "f1_val_std": 0.020,
            "precision_val_mean": 0.955,
            "recall_val_mean": 0.946,
            "f1_train_mean": 0.985,
        },
        {
            "k": 25,
            "f1_val_mean": 0.905,
            "f1_val_std": 0.022,
            "precision_val_mean": 0.920,
            "recall_val_mean": 0.892,
            "f1_train_mean": 0.910,
        },
    ]
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def test_identify_e_annotate_scenarios_curva_sintetica_dod_05_rn_05_cs_01() -> None:
    """DOD-05 / RN-05 / CS-01: identifica os 3 K exatos sem mutar o DataFrame de entrada."""
    raw_df = _make_synthetic_cv_df()
    raw_copy = raw_df.copy()

    summary = identify_scenarios(raw_df)
    assert summary == ScenarioSummary(
        overfitting_k=1,
        good_generalization_k=5,
        underfitting_k=51,
    )

    analyzed_df, annotated_summary = annotate_scenarios(raw_df)
    assert annotated_summary == summary
    pd.testing.assert_frame_equal(raw_df, raw_copy)

    assert tuple(analyzed_df.columns) == ANALYSIS_COLUMNS
    assert analyzed_df["k"].tolist() == [1, 3, 5, 11, 25, 51]

    expected_labels = {
        1: SCENARIO_OVERFITTING,
        3: SCENARIO_INTERMEDIATE,
        5: SCENARIO_GOOD_GENERALIZATION,
        11: SCENARIO_INTERMEDIATE,
        25: SCENARIO_INTERMEDIATE,
        51: SCENARIO_UNDERFITTING,
    }
    assert dict(zip(analyzed_df["k"], analyzed_df["cenario"], strict=True)) == expected_labels


def test_identify_scenarios_desempates_deterministicos_rn_05() -> None:
    """RN-05: aplica critérios determinísticos de desempate (menor std no ótimo, maior K no fim)."""
    df = pd.DataFrame(
        [
            {
                "k": 1,
                "f1_val_mean": 0.920,
                "f1_val_std": 0.025,
                "precision_val_mean": 0.920,
                "recall_val_mean": 0.920,
                "f1_train_mean": 0.990,
            },
            {
                "k": 3,
                "f1_val_mean": 0.920,
                "f1_val_std": 0.025,
                "precision_val_mean": 0.920,
                "recall_val_mean": 0.920,
                "f1_train_mean": 0.990,
            },
            {
                "k": 5,
                "f1_val_mean": 0.960,
                "f1_val_std": 0.020,
                "precision_val_mean": 0.960,
                "recall_val_mean": 0.960,
                "f1_train_mean": 0.975,
            },
            {
                "k": 7,
                "f1_val_mean": 0.960,
                "f1_val_std": 0.012,
                "precision_val_mean": 0.960,
                "recall_val_mean": 0.960,
                "f1_train_mean": 0.972,
            },
            {
                "k": 31,
                "f1_val_mean": 0.840,
                "f1_val_std": 0.030,
                "precision_val_mean": 0.860,
                "recall_val_mean": 0.820,
                "f1_train_mean": 0.845,
            },
            {
                "k": 51,
                "f1_val_mean": 0.840,
                "f1_val_std": 0.030,
                "precision_val_mean": 0.860,
                "recall_val_mean": 0.820,
                "f1_train_mean": 0.845,
            },
        ],
        columns=RESULT_COLUMNS,
    )

    summary = identify_scenarios(df)
    assert summary == ScenarioSummary(
        overfitting_k=1,
        good_generalization_k=7,
        underfitting_k=51,
    )


@pytest.mark.parametrize(
    ("overfit_k", "good_k", "underfit_k"),
    [
        (5, 5, 21),
        (7, 5, 21),
        (1, 21, 21),
        (1, 25, 21),
        (0, 5, 21),
        (-1, 5, 21),
        (True, 5, 21),
        (1, 5.0, 21),
    ],
)
def test_scenario_summary_rejeita_ordem_ou_tipos_invalidos_rn_05_cs_02(
    overfit_k: object,
    good_k: object,
    underfit_k: object,
) -> None:
    """RN-05 / CS-02: ScenarioSummary exige inteiros estritos ordenados crescentemente."""
    with pytest.raises(ValueError, match="RN-05"):
        ScenarioSummary(
            overfitting_k=overfit_k,  # type: ignore[arg-type]
            good_generalization_k=good_k,  # type: ignore[arg-type]
            underfitting_k=underfit_k,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("mutator", "expected_pattern"),
    [
        ("not_df", "CS-02"),
        ("bad_columns", "CS-02"),
        ("too_few_rows", "RN-05"),
        ("nan_value", "CS-02"),
        ("inf_value", "CS-02"),
        ("non_numeric_col", "CS-02"),
        ("bool_k", "CE-01"),
        ("zero_k", "CE-01"),
        ("duplicate_k", "CE-01"),
        ("metric_above_one", "CS-02"),
        ("negative_std", "CS-02"),
        ("peak_at_min_k", "RN-05"),
        ("peak_at_max_k", "RN-05"),
        ("no_overfit_gap", "RN-05"),
        ("no_underfit_train_drop", "RN-05"),
    ],
)
def test_identify_scenarios_rejeita_entradas_ou_curvas_invalidas_rn_05_cs_02(
    mutator: str,
    expected_pattern: str,
) -> None:
    """RN-05 / CE-01 / CS-02: falha com ValueError em DataFrames corrompidos ou degenerados."""
    df = _make_synthetic_cv_df().sort_values("k").reset_index(drop=True)

    if mutator == "not_df":
        bad_input: object = [{"k": 1}]
    elif mutator == "bad_columns":
        bad_input = df.drop(columns=["recall_val_mean"])
    elif mutator == "too_few_rows":
        bad_input = df.iloc[:2].copy()
    elif mutator == "nan_value":
        df.loc[0, "f1_val_mean"] = np.nan
        bad_input = df
    elif mutator == "inf_value":
        df.loc[0, "f1_val_std"] = np.inf
        bad_input = df
    elif mutator == "non_numeric_col":
        bad_obj = df.astype({"f1_val_mean": "object"})
        bad_obj.loc[0, "f1_val_mean"] = "invalido"
        bad_input = bad_obj
    elif mutator == "bool_k":
        bad_obj = df.astype({"k": "object"})
        bad_obj.loc[0, "k"] = True
        bad_input = bad_obj
    elif mutator == "zero_k":
        df.loc[0, "k"] = 0
        bad_input = df
    elif mutator == "duplicate_k":
        df.loc[1, "k"] = int(df.loc[0, "k"])
        bad_input = df
    elif mutator == "metric_above_one":
        df.loc[0, "f1_train_mean"] = 1.05
        bad_input = df
    elif mutator == "negative_std":
        df.loc[0, "f1_val_std"] = -0.001
        bad_input = df
    elif mutator == "peak_at_min_k":
        df.loc[df["k"] == 1, "f1_val_mean"] = 0.995
        bad_input = df
    elif mutator == "peak_at_max_k":
        df.loc[df["k"] == 51, "f1_val_mean"] = 0.995
        bad_input = df
    elif mutator == "no_overfit_gap":
        df.loc[df["k"] < 5, "f1_train_mean"] = 0.900
        df.loc[df["k"] < 5, "f1_val_mean"] = 0.920
        bad_input = df
    elif mutator == "no_underfit_train_drop":
        df.loc[df["k"] > 5, "f1_train_mean"] = 0.990
        bad_input = df
    else:  # pragma: no cover
        raise AssertionError(f"Mutator desconhecido: {mutator}")

    with pytest.raises(ValueError, match=expected_pattern):
        identify_scenarios(bad_input)  # type: ignore[arg-type]


def test_save_metrics_csv_roundtrip_e_falha_sem_arquivo_parcial_fl_02_cs_01_cs_02(
    tmp_path: Path,
) -> None:
    """FL-02 / CS-01 / CS-02: persiste CSV válido sem NaN e não cria arquivos em erro."""
    analyzed_df, _ = annotate_scenarios(_make_synthetic_cv_df())
    csv_path = tmp_path / "nested" / "metricas_cv.csv"

    saved = save_metrics_csv(analyzed_df, output_path=csv_path)
    assert saved == csv_path
    assert csv_path.is_file()

    loaded = pd.read_csv(csv_path, encoding="utf-8")
    assert not loaded.isna().any().any()
    assert tuple(loaded.columns) == ANALYSIS_COLUMNS
    pd.testing.assert_frame_equal(loaded, analyzed_df)

    # Caminhos ou DataFrames inválidos não devem criar pastas nem arquivos parciais (FL-02)
    aborted_dir = tmp_path / "nao_deve_existir"
    with pytest.raises(ValueError, match="CS-02"):
        save_metrics_csv(analyzed_df, output_path=aborted_dir / "saida.txt")
    assert not aborted_dir.exists()

    with pytest.raises(ValueError, match="CS-02"):
        save_metrics_csv(analyzed_df, output_path="   ")

    with pytest.raises(ValueError, match="CS-02"):
        save_metrics_csv(analyzed_df, output_path=tmp_path)

    with pytest.raises(ValueError, match="CS-02"):
        save_metrics_csv(analyzed_df, output_path=123)  # type: ignore[arg-type]

    bad_label_df = analyzed_df.copy()
    bad_label_df.loc[0, "cenario"] = "Desconhecido"
    with pytest.raises(ValueError, match="CS-02"):
        save_metrics_csv(bad_label_df, output_path=aborted_dir / "metricas_cv.csv")
    assert not aborted_dir.exists()

    missing_scenario_df = analyzed_df.copy()
    missing_scenario_df.loc[missing_scenario_df["cenario"] == SCENARIO_OVERFITTING, "cenario"] = (
        SCENARIO_INTERMEDIATE
    )
    with pytest.raises(ValueError, match="RN-05"):
        save_metrics_csv(missing_scenario_df, output_path=aborted_dir / "metricas_cv.csv")
    assert not aborted_dir.exists()


def test_run_experiment_breast_cancer_real_e_determinismo_dod_05_dod_06_fl_01_pt_05(
    tmp_path: Path,
) -> None:
    """DOD-05 / DOD-06 / FL-01 / PT-05: executa Breast Cancer real, aponta K e gera CSV fiel."""
    csv_1 = tmp_path / "run1" / "metricas_cv.csv"
    csv_2 = tmp_path / "run2" / "metricas_cv.csv"

    res_1 = run_experiment(config=DEFAULT_CONFIG, output_csv_path=csv_1)
    res_2 = run_experiment(config=DEFAULT_CONFIG, output_csv_path=csv_2)

    assert res_1.scenarios == ScenarioSummary(
        overfitting_k=1,
        good_generalization_k=3,
        underfitting_k=221,
    )
    assert res_2.scenarios == res_1.scenarios
    pd.testing.assert_frame_equal(res_1.metrics_df, res_2.metrics_df)

    loaded_csv = pd.read_csv(csv_1, encoding="utf-8")
    assert not loaded_csv.isna().any().any()
    pd.testing.assert_frame_equal(loaded_csv, res_1.metrics_df)

    df = res_1.metrics_df
    row_over = df.loc[df["k"] == 1].iloc[0]
    row_good = df.loc[df["k"] == 3].iloc[0]
    row_under = df.loc[df["k"] == 221].iloc[0]

    assert row_over["cenario"] == SCENARIO_OVERFITTING
    assert float(row_over["f1_train_mean"]) == pytest.approx(1.0)
    assert float(row_over["f1_val_mean"]) < float(row_good["f1_val_mean"])

    assert row_good["cenario"] == SCENARIO_GOOD_GENERALIZATION
    assert float(row_good["f1_val_mean"]) == pytest.approx(float(df["f1_val_mean"].max()))

    assert row_under["cenario"] == SCENARIO_UNDERFITTING
    assert float(row_under["f1_val_mean"]) == pytest.approx(float(df["f1_val_mean"].min()))
    assert float(row_under["f1_train_mean"]) == pytest.approx(float(df["f1_train_mean"].min()))

    # Falha rápida sem criar diretório em caso de caminho ou config inválidos (FL-02)
    invalid_target = tmp_path / "abortado" / "metricas_cv.bin"
    with pytest.raises(ValueError, match="CS-02"):
        run_experiment(config=DEFAULT_CONFIG, output_csv_path=invalid_target)
    assert not invalid_target.parent.exists()


def test_cli_main_e_modulo_imprimem_tabela_e_salvam_csv_dod_06_cs_01_pt_06(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """DOD-06 / CS-01 / PT-06: CLI `python -m src.run_experiment` gera tabela e salva CSV."""
    direct_csv = tmp_path / "cli_direct" / "metricas_cv.csv"
    exit_code = main(["--output-csv", str(direct_csv)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert direct_csv.is_file()
    assert "Overfitting       : K = 1" in captured.out
    assert "Boa Generalização : K = 3" in captured.out
    assert "Underfitting      : K = 221" in captured.out
    assert direct_csv.as_posix() in captured.out

    sub_csv = tmp_path / "cli_subprocess" / "metricas_cv.csv"
    proc = subprocess.run(
        [sys.executable, "-m", "src.run_experiment", "--output-csv", str(sub_csv)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0
    assert sub_csv.is_file()

    expected_res = run_experiment(config=DEFAULT_CONFIG, output_csv_path=sub_csv)
    assert format_experiment_report(expected_res) in proc.stdout
