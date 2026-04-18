"""
evaluation.py
-------------
Evaluates trained classifiers and produces:
  - Per-model metric DataFrames (accuracy, precision, recall, F1)
  - Combined comparison CSV
  - Confusion matrix grid (PNG)
  - F1-score bar chart (PNG)
"""

import os
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from config import Config


# ── Metric computation ────────────────────────────────────────────────────────

def compute_metrics(
    clf,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    condition: str,
) -> dict:
    """
    Return a flat metrics dict for a single model / condition.

    Parameters
    ----------
    clf        : fitted sklearn estimator
    X_test     : test features
    y_test     : true labels
    model_name : e.g. 'Logistic Regression'
    condition  : 'Baseline' or 'Augmented'
    """
    y_pred = clf.predict(X_test)
    avg = "macro"
    return {
        "Model": model_name,
        "Condition": condition,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average=avg, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, average=avg, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, average=avg, zero_division=0), 4),
    }


def build_metrics_table(
    baseline_models: dict,
    augmented_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Compute metrics for every model × condition combination and return
    a single comparison DataFrame.
    """
    rows = []
    for name, clf in baseline_models.items():
        rows.append(compute_metrics(clf, X_test, y_test, name, "Baseline"))
    for name, clf in augmented_models.items():
        rows.append(compute_metrics(clf, X_test, y_test, name, "Augmented"))
    return pd.DataFrame(rows)


def save_metrics(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[evaluation] Metrics saved → {path}")


# ── Confusion matrices ────────────────────────────────────────────────────────

def plot_confusion_matrices(
    baseline_models: dict,
    augmented_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_names: list,
    path: str,
) -> None:
    """
    Render a grid of confusion matrices: rows = models, cols = condition.
    """
    model_names = list(baseline_models.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(
        n_models, 2,
        figsize=(10, 4 * n_models),
        squeeze=False,
    )
    fig.suptitle("Confusion Matrices: Baseline vs Augmented", fontsize=14, y=1.01)

    for row_idx, name in enumerate(model_names):
        for col_idx, (condition, models) in enumerate(
            [("Baseline", baseline_models), ("Augmented", augmented_models)]
        ):
            ax = axes[row_idx][col_idx]
            y_pred = models[name].predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            _draw_cm(ax, cm, class_names)
            ax.set_title(f"{name}\n({condition})", fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[evaluation] Confusion matrices saved → {path}")


def _draw_cm(ax, cm: np.ndarray, class_names: list) -> None:
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center", va="center",
            color="white" if cm[i, j] > thresh else "black",
            fontsize=9,
        )


# ── Bar chart ─────────────────────────────────────────────────────────────────

def plot_f1_comparison(
    metrics_df: pd.DataFrame,
    path: str,
) -> None:
    """
    Grouped bar chart of macro-F1 scores: Baseline vs Augmented per model.
    """
    model_names = metrics_df["Model"].unique().tolist()
    x = np.arange(len(model_names))
    width = 0.35

    baseline = metrics_df[metrics_df["Condition"] == "Baseline"].set_index("Model")["F1"]
    augmented = metrics_df[metrics_df["Condition"] == "Augmented"].set_index("Model")["F1"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, [baseline[m] for m in model_names], width,
                   label="Baseline (real only)", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width / 2, [augmented[m] for m in model_names], width,
                   label="Augmented (real + synthetic)", color="#DD8452", alpha=0.85)

    ax.set_ylabel("Macro F1-Score", fontsize=11)
    ax.set_title(
        "Downstream Classification Performance:\nBaseline vs. Synthetic Augmentation",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Label each bar
    for bar in bars1:
        ax.annotate(
            f"{bar.get_height():.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )
    for bar in bars2:
        ax.annotate(
            f"{bar.get_height():.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[evaluation] F1 bar chart saved → {path}")
