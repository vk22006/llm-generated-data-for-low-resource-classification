"""
synthetic_generator.py
----------------------
LLM-style synthetic tabular data generator (offline / rule-based).

Design rationale
~~~~~~~~~~~~~~~~
In a production setting one would call an LLM with a structured prompt such as:

  "Given these feature statistics for class {c}: mean={μ}, std={σ},
   min={lo}, max={hi}, generate {n} realistic rows as JSON."

Because we want the project to run fully offline and deterministically, we
replicate the *spirit* of that approach with a parametric sampler:

  1. Fit per-class Gaussian statistics on the real (low-resource) training data.
  2. For each synthetic row, draw a base sample from a real row (resampling)
     and perturb it with calibrated Gaussian noise – mimicking the slight
     distributional variation an LLM would introduce.
  3. Clip values to the observed [min, max] range of each feature so that
     synthetic rows are always within the plausible domain.

This produces samples that are *statistically plausible*, *distributionally
similar* to the training data, and *class-balanced* – exactly what an LLM
prompt would be asked to deliver.
"""

import numpy as np
import pandas as pd
from typing import List

from config import Config


def generate_synthetic_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: List[str],
    cfg: Config,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate synthetic tabular rows using a prompt-inspired parametric approach.

    Parameters
    ----------
    X_train      : real low-resource training features (scaled)
    y_train      : corresponding labels
    feature_names: list of feature column names
    cfg          : experiment config

    Returns
    -------
    X_syn : pd.DataFrame  – synthetic feature rows
    y_syn : pd.Series     – synthetic labels
    """
    rng = np.random.default_rng(cfg.random_seed)

    classes = sorted(y_train.unique())
    n_classes = len(classes)

    # Distribute synthetic samples proportionally across classes
    class_counts = y_train.value_counts().sort_index()
    total_real = class_counts.sum()
    synthetic_per_class = {
        c: max(1, round(cfg.n_synthetic * class_counts[c] / total_real))
        for c in classes
    }

    # Adjust rounding drift so total == n_synthetic
    diff = cfg.n_synthetic - sum(synthetic_per_class.values())
    majority_class = class_counts.idxmax()
    synthetic_per_class[majority_class] += diff

    # Per-class feature statistics (used for clipping bounds)
    stats: dict = {}
    for c in classes:
        mask = y_train == c
        subset = X_train[mask]
        stats[c] = {
            "mean": subset.mean().values,
            "std": subset.std().values,
            "min": subset.min().values,
            "max": subset.max().values,
            "rows": subset.values,
        }

    syn_X_list, syn_y_list = [], []

    for c in classes:
        n = synthetic_per_class[c]
        s = stats[c]
        real_rows = s["rows"]

        # Step 1 – resample real rows (bootstrapping)
        idx = rng.integers(0, len(real_rows), size=n)
        base = real_rows[idx].copy()

        # Step 2 – add calibrated Gaussian noise (simulates LLM variation)
        noise = rng.normal(
            loc=0.0,
            scale=cfg.synthetic_noise_std * s["std"],
            size=base.shape,
        )
        synthetic_rows = base + noise

        # Step 3 – clip to plausible domain
        synthetic_rows = np.clip(synthetic_rows, s["min"], s["max"])

        syn_X_list.append(synthetic_rows)
        syn_y_list.extend([c] * n)

    X_syn = pd.DataFrame(np.vstack(syn_X_list), columns=feature_names)
    y_syn = pd.Series(syn_y_list, name="label", dtype=int)

    # Shuffle
    order = rng.permutation(len(X_syn))
    X_syn = X_syn.iloc[order].reset_index(drop=True)
    y_syn = y_syn.iloc[order].reset_index(drop=True)

    print(
        f"[synthetic_generator] Generated {len(X_syn)} synthetic rows "
        f"(target: {cfg.n_synthetic})\n"
        f"[synthetic_generator] Class distribution: "
        f"{y_syn.value_counts().sort_index().to_dict()}"
    )

    return X_syn, y_syn


def save_synthetic_data(
    X_syn: pd.DataFrame,
    y_syn: pd.Series,
    path: str,
) -> None:
    """Persist synthetic data to CSV for reproducibility and audit."""
    df = X_syn.copy()
    df["label"] = y_syn.values
    df.to_csv(path, index=False)
    print(f"[synthetic_generator] Saved synthetic data → {path}")
