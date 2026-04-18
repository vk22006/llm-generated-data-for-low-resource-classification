"""
utils.py
--------
Shared helper utilities for the experiment pipeline.
"""

import os
import sys
import pandas as pd


def ensure_dirs(*paths: str) -> None:
    """Create directories if they do not already exist."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


def print_section(title: str) -> None:
    """Print a formatted section header to stdout."""
    line = "─" * 60
    print(f"\n{line}")
    print(f"  {title}")
    print(line)


def print_metrics_table(df: pd.DataFrame) -> None:
    """Render a readable metrics table to stdout."""
    print(df.to_string(index=False))


def delta_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-model improvement (Augmented − Baseline) for each metric.

    Returns a DataFrame with columns: Model, ΔAccuracy, ΔPrecision, ΔRecall, ΔF1
    """
    baseline = df[df["Condition"] == "Baseline"].set_index("Model")
    augmented = df[df["Condition"] == "Augmented"].set_index("Model")
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    delta = augmented[metrics] - baseline[metrics]
    delta.columns = [f"Δ{m}" for m in metrics]
    return delta.reset_index()
