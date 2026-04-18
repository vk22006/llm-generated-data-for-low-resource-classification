"""
main.py
-------
Entry point for the synthetic augmentation experiment.

Usage examples
--------------
  python main.py                                  # defaults
  python main.py --dataset wine --n_synthetic 200
  python main.py --low_resource_ratio 0.3 --seed 7
  python main.py --help
"""

import argparse
import os
import sys

import pandas as pd

from config import Config
from data_loader import load_dataset
from synthetic_generator import generate_synthetic_data, save_synthetic_data
from model import train_models
from evaluation import (
    build_metrics_table,
    save_metrics,
    plot_confusion_matrices,
    plot_f1_comparison,
)
from utils import ensure_dirs, print_section, print_metrics_table, delta_summary


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="LLM-Style Synthetic Augmentation for Low-Resource Tabular Classification"
    )
    parser.add_argument("--dataset", default="breast_cancer",
                        choices=["breast_cancer", "wine", "iris"],
                        help="sklearn built-in dataset (default: breast_cancer)")
    parser.add_argument("--low_resource_ratio", type=float, default=0.35,
                        help="Fraction of training data to keep (default: 0.35)")
    parser.add_argument("--test_size", type=float, default=0.25,
                        help="Test split fraction (default: 0.25)")
    parser.add_argument("--n_synthetic", type=int, default=150,
                        help="Number of synthetic rows to generate (default: 150)")
    parser.add_argument("--noise_std", type=float, default=0.08,
                        help="Noise std for synthetic generation (default: 0.08)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Global random seed (default: 42)")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--plots_dir", default="plots")
    args = parser.parse_args()

    cfg = Config(
        dataset=args.dataset,
        low_resource_ratio=args.low_resource_ratio,
        test_size=args.test_size,
        n_synthetic=args.n_synthetic,
        synthetic_noise_std=args.noise_std,
        random_seed=args.seed,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
    )
    cfg.synthetic_csv = os.path.join(cfg.data_dir, "synthetic_samples.csv")
    cfg.metrics_csv = os.path.join(cfg.results_dir, "metrics_comparison.csv")
    cfg.confusion_png = os.path.join(cfg.plots_dir, "confusion_matrices.png")
    cfg.bar_chart_png = os.path.join(cfg.plots_dir, "f1_comparison.png")
    return cfg


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(cfg: Config) -> None:
    ensure_dirs(cfg.data_dir, cfg.results_dir, cfg.plots_dir)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print_section("1. Data Loading")
    (
        X_train_lr, X_test,
        y_train_lr, y_test,
        feature_names, class_names, scaler,
    ) = load_dataset(cfg)

    # ── 2. Generate synthetic data ────────────────────────────────────────────
    print_section("2. Synthetic Data Generation (LLM-Style)")
    X_syn, y_syn = generate_synthetic_data(X_train_lr, y_train_lr, feature_names, cfg)
    save_synthetic_data(X_syn, y_syn, cfg.synthetic_csv)

    # ── 3. Assemble augmented training set ────────────────────────────────────
    print_section("3. Training Set Assembly")
    X_aug = pd.concat([X_train_lr, X_syn], ignore_index=True)
    y_aug = pd.concat([y_train_lr, y_syn], ignore_index=True)
    print(f"  Baseline train size : {len(X_train_lr)} rows")
    print(f"  Augmented train size: {len(X_aug)} rows "
          f"(+{len(X_syn)} synthetic)")

    # ── 4. Train models ───────────────────────────────────────────────────────
    print_section("4. Model Training")
    print("  >> Baseline (real data only)")
    baseline_models = train_models(X_train_lr, y_train_lr, cfg, label="baseline")
    print("  >> Augmented (real + synthetic)")
    augmented_models = train_models(X_aug, y_aug, cfg, label="augmented")

    # ── 5. Evaluation ─────────────────────────────────────────────────────────
    print_section("5. Evaluation")
    metrics_df = build_metrics_table(
        baseline_models, augmented_models, X_test, y_test
    )
    save_metrics(metrics_df, cfg.metrics_csv)

    # ── 6. Plots ──────────────────────────────────────────────────────────────
    print_section("6. Generating Plots")
    plot_confusion_matrices(
        baseline_models, augmented_models, X_test, y_test,
        class_names, cfg.confusion_png,
    )
    plot_f1_comparison(metrics_df, cfg.bar_chart_png)

    # ── 7. Summary ────────────────────────────────────────────────────────────
    print_section("7. Results Summary")
    print_metrics_table(metrics_df)

    print_section("8. Δ Impact of Synthetic Augmentation")
    delta_df = delta_summary(metrics_df)
    print_metrics_table(delta_df)
    delta_path = os.path.join(cfg.results_dir, "delta_summary.csv")
    delta_df.to_csv(delta_path, index=False)

    print_section("Experiment Complete")
    print(f"  Synthetic data : {cfg.synthetic_csv}")
    print(f"  Metrics CSV    : {cfg.metrics_csv}")
    print(f"  Delta CSV      : {delta_path}")
    print(f"  Confusion grid : {cfg.confusion_png}")
    print(f"  F1 bar chart   : {cfg.bar_chart_png}")


if __name__ == "__main__":
    cfg = parse_args()
    run(cfg)
