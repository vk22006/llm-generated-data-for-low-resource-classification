"""
config.py
---------
Central configuration for the synthetic augmentation experiment.
All parameters can be overridden via CLI (see main.py).
"""

from dataclasses import dataclass


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────────
    dataset: str = "breast_cancer"   # sklearn built-in dataset name
    low_resource_ratio: float = 0.35  # fraction of training data to keep
    test_size: float = 0.25           # held-out test fraction
    random_seed: int = 42

    # ── Synthetic generation ──────────────────────────────────────────────────
    n_synthetic: int = 150            # synthetic rows to generate
    synthetic_noise_std: float = 0.08 # Gaussian noise added to resampled rows

    # ── Output paths ─────────────────────────────────────────────────────────
    data_dir: str = "data"
    results_dir: str = "results"
    plots_dir: str = "plots"

    # ── Derived filenames (set after init if needed) ──────────────────────────
    synthetic_csv: str = "data/synthetic_samples.csv"
    metrics_csv: str = "results/metrics_comparison.csv"
    confusion_png: str = "plots/confusion_matrices.png"
    bar_chart_png: str = "plots/f1_comparison.png"
