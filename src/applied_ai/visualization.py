"""Publication-quality chart generation for evaluation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from applied_ai.evaluation import TaskResult

PALETTE = ["#2563EB", "#0EA5E9", "#10B981"]


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def generate_task_figures(result: TaskResult, figures_dir: Path) -> list[Path]:
    """Generate comparison and diagnostic charts for a single ``TaskResult``."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if result.spec.task_type == "classification":
        saved.append(_plot_classification_comparison(result, figures_dir))
        saved.append(_plot_confusion_matrix(result, figures_dir))
    else:
        saved.append(_plot_regression_comparison(result, figures_dir))
        saved.append(_plot_residuals(result, figures_dir))

    return saved


def _plot_classification_comparison(result: TaskResult, figures_dir: Path) -> Path:
    names = [m["model"] for m in result.metrics]
    acc = [m["accuracy"] for m in result.metrics]
    f1 = [m["macro_f1"] for m in result.metrics]
    cv_mean = [m["cv_score_mean"] for m in result.metrics]
    cv_std = [m["cv_score_std"] for m in result.metrics]

    x = np.arange(len(names))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    b1 = ax.bar(x - w, acc, width=w, label="Test Accuracy", color=PALETTE[0])
    b2 = ax.bar(x, f1, width=w, label="Test Macro-F1", color=PALETTE[1])
    b3 = ax.bar(
        x + w,
        cv_mean,
        width=w,
        yerr=cv_std,
        capsize=4,
        label="5-Fold CV Macro-F1 (±1 std)",
        color=PALETTE[2],
    )

    for idx, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            val = bar.get_height()
            offset = (cv_std[i] + 0.006) if idx == 2 else 0.006
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x, names)
    ax.set_ylim(0.75, 1.09)
    ax.set_ylabel("Score")
    ax.set_title(f"{result.spec.title} — Model Comparison", fontweight="bold", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=8.8)

    out = figures_dir / f"{result.spec.key}_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_confusion_matrix(result: TaskResult, figures_dir: Path) -> Path:
    assert result.conf_matrix is not None
    labels = (
        list(result.spec.class_names)
        if result.spec.class_names
        else [str(i) for i in range(result.conf_matrix.shape[0])]
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    sns.heatmap(
        result.conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.6,
        linecolor="#E2E8F0",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        f"{result.spec.title}\nConfusion Matrix ({result.best_model_name})",
        fontweight="bold",
    )

    out = figures_dir / f"{result.spec.key}_confusion_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_regression_comparison(result: TaskResult, figures_dir: Path) -> Path:
    names = [m["model"] for m in result.metrics]
    mae = [m["mae"] for m in result.metrics]
    r2 = [m["r2"] for m in result.metrics]
    cv_r2 = [m["cv_score_mean"] for m in result.metrics]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))

    bars_mae = axes[0].bar(names, mae, color=PALETTE)
    axes[0].set_title("Test MAE (Lower is Better)", fontweight="bold")
    axes[0].set_ylabel("MAE")
    axes[0].tick_params(axis="x", rotation=15)
    for bar in bars_mae:
        val = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}", ha="center", fontsize=8.5)

    x = np.arange(len(names))
    w = 0.35
    b_test = axes[1].bar(x - w / 2, r2, width=w, label="Test R²", color=PALETTE[0])
    b_cv = axes[1].bar(x + w / 2, cv_r2, width=w, label="5-Fold CV R²", color=PALETTE[2])
    axes[1].set_xticks(x, names, rotation=15)
    axes[1].set_ylim(0, max(max(r2), max(cv_r2)) + 0.16)
    axes[1].set_title("R² Score (Higher is Better)", fontweight="bold")
    axes[1].set_ylabel("R²")
    axes[1].legend(frameon=True)
    for bars in (b_test, b_cv):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", fontsize=8)

    fig.suptitle(f"{result.spec.title} — Model Comparison", fontweight="bold", y=1.03)
    out = figures_dir / f"{result.spec.key}_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_residuals(result: TaskResult, figures_dir: Path) -> Path:
    y_true = result.y_test
    y_pred = result.y_pred_best
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))

    axes[0].scatter(y_true, y_pred, alpha=0.75, color=PALETTE[0], edgecolor="white", s=48)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, linestyle="--", color="#EF4444", linewidth=1.4, label="Ideal fit")
    axes[0].set_xlabel("Actual Progression Score")
    axes[0].set_ylabel("Predicted Progression Score")
    axes[0].set_title(f"Actual vs. Predicted ({result.best_model_name})", fontweight="bold")
    axes[0].legend(frameon=True)

    axes[1].scatter(y_pred, residuals, alpha=0.75, color=PALETTE[2], edgecolor="white", s=48)
    axes[1].axhline(0, linestyle="--", color="#EF4444", linewidth=1.4)
    axes[1].set_xlabel("Predicted Progression Score")
    axes[1].set_ylabel("Residual (Actual − Predicted)")
    axes[1].set_title("Residuals Diagnostic", fontweight="bold")

    fig.suptitle(f"{result.spec.title} — Diagnostics", fontweight="bold", y=1.03)
    out = figures_dir / f"{result.spec.key}_residuals.png"
    fig.savefig(out)
    plt.close(fig)
    return out
