"""Geração dos gráficos dos resultados experimentais (curva de validação e métricas CV)."""

from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import (
    SCENARIO_GOOD_GENERALIZATION,
    SCENARIO_OVERFITTING,
    SCENARIO_UNDERFITTING,
)

DEFAULT_RESULTS_DIR: Final[Path] = Path("results")
VALIDATION_CURVE_FILENAME: Final[str] = "curva_validacao_f1.png"
METRICS_COMPARISON_FILENAME: Final[str] = "metricas_cv_comparativo.png"


def plot_validation_curve(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    """Gera a curva F1 Treino vs. Validação (± std) destacando os três cenários."""
    df = metrics_df.sort_values("k").reset_index(drop=True)
    x_pos = list(range(len(df)))
    k_labels = [str(int(k)) for k in df["k"]]

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=160, layout="constrained")

    ax.plot(
        x_pos,
        df["f1_train_mean"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#2b6cb0",
        label="F1 Treino (média 5-fold)",
    )
    ax.plot(
        x_pos,
        df["f1_val_mean"],
        marker="o",
        linewidth=2.2,
        color="#c53030",
        label="F1 Validação (média 5-fold)",
    )
    ax.fill_between(
        x_pos,
        df["f1_val_mean"] - df["f1_val_std"],
        df["f1_val_mean"] + df["f1_val_std"],
        color="#c53030",
        alpha=0.14,
        label="± 1 desvio padrão (Validação)",
    )

    scenario_styles = {
        SCENARIO_OVERFITTING: ("#d97706", (8, -46)),
        SCENARIO_GOOD_GENERALIZATION: ("#15803d", (18, 22)),
        SCENARIO_UNDERFITTING: ("#7c3aed", (-138, -16)),
    }
    for idx, row in enumerate(df.itertuples(index=False)):
        cenario = str(row.cenario)
        if cenario not in scenario_styles:
            continue
        color, offset = scenario_styles[cenario]
        f1_val = float(row.f1_val_mean)
        ax.scatter(
            [idx],
            [f1_val],
            s=90,
            color=color,
            zorder=5,
            edgecolors="white",
            linewidths=1.2,
        )
        ax.annotate(
            f"{cenario}\n(K={int(row.k)}, F1={f1_val:.4f})",
            xy=(idx, f1_val),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.92,
            },
            arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.0},
        )

    ax.set_title(
        "Curva de Validação — KNN (n_neighbors) no Breast Cancer Wisconsin",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("n_neighbors (K)", fontsize=10)
    ax.set_ylabel("F1-Score (macro)", fontsize=10)
    ax.set_xticks(x_pos, k_labels)
    ax.set_ylim(0.78, 1.06)
    ax.grid(visible=True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_metrics_comparison(metrics_df: pd.DataFrame, output_path: Path) -> Path:
    """Gera o comparativo das médias de F1-Score, Precisão e Recall nos 5 folds."""
    df = metrics_df.sort_values("k").reset_index(drop=True)
    x_pos = list(range(len(df)))
    k_labels = [str(int(k)) for k in df["k"]]

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160, layout="constrained")

    ax.plot(
        x_pos,
        df["f1_val_mean"],
        marker="o",
        linewidth=2.2,
        color="#c53030",
        label="F1-Score médio (Validação)",
    )
    ax.plot(
        x_pos,
        df["precision_val_mean"],
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color="#2b6cb0",
        label="Precisão média (Validação)",
    )
    ax.plot(
        x_pos,
        df["recall_val_mean"],
        marker="s",
        linestyle="-.",
        linewidth=1.8,
        color="#15803d",
        label="Recall médio (Validação)",
    )

    good_matches = df.index[df["cenario"] == SCENARIO_GOOD_GENERALIZATION].tolist()
    if good_matches:
        good_idx = good_matches[0]
        good_k = int(df.loc[good_idx, "k"])
        ax.axvline(
            good_idx,
            color="#15803d",
            linestyle=":",
            linewidth=1.2,
            alpha=0.75,
            label=f"Boa Generalização (K={good_k})",
        )

    ax.set_title(
        "Métricas Médias na Validação Cruzada 5-Fold por Valor de K",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("n_neighbors (K)", fontsize=10)
    ax.set_ylabel("Pontuação média (macro)", fontsize=10)
    ax.set_xticks(x_pos, k_labels)
    ax.set_ylim(0.78, 1.00)
    ax.grid(visible=True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_plots(
    metrics_df: pd.DataFrame,
    output_dir: Path = DEFAULT_RESULTS_DIR,
) -> tuple[Path, Path]:
    """Gera os dois gráficos essenciais do experimento no diretório especificado."""
    validation_curve_path = plot_validation_curve(
        metrics_df, output_dir / VALIDATION_CURVE_FILENAME
    )
    metrics_comparison_path = plot_metrics_comparison(
        metrics_df, output_dir / METRICS_COMPARISON_FILENAME
    )
    return validation_curve_path, metrics_comparison_path
