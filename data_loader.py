"""
data_loader.py
--------------
Loads a sklearn built-in dataset, applies a low-resource split, and returns
standardised train/test DataFrames ready for downstream use.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import Config

_DATASET_LOADERS = {
    "breast_cancer": load_breast_cancer,
    "wine": load_wine,
    "iris": load_iris,
}


def load_dataset(cfg: Config):
    """
    Load a built-in sklearn dataset and simulate a low-resource scenario.

    Returns
    -------
    X_train_lr : pd.DataFrame   – low-resource training features
    X_test     : pd.DataFrame   – full held-out test features
    y_train_lr : pd.Series      – low-resource training labels
    y_test     : pd.Series      – held-out test labels
    feature_names : list[str]
    class_names   : list[str]
    scaler        : fitted StandardScaler
    """
    if cfg.dataset not in _DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset '{cfg.dataset}'. "
            f"Choose from: {list(_DATASET_LOADERS)}"
        )

    raw = _DATASET_LOADERS[cfg.dataset]()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = pd.Series(raw.target, name="label")
    feature_names = list(raw.feature_names)
    class_names = list(raw.target_names)

    # ── Full train/test split ─────────────────────────────────────────────────
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_seed,
        stratify=y,
    )

    # ── Simulate low-resource setting ────────────────────────────────────────
    X_train_lr, _, y_train_lr, _ = train_test_split(
        X_train_full, y_train_full,
        train_size=cfg.low_resource_ratio,
        random_state=cfg.random_seed,
        stratify=y_train_full,
    )

    # ── Feature scaling (fit on low-resource train only) ─────────────────────
    scaler = StandardScaler()
    X_train_lr = pd.DataFrame(
        scaler.fit_transform(X_train_lr),
        columns=feature_names,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names,
    )

    print(
        f"[data_loader] Dataset      : {cfg.dataset}\n"
        f"[data_loader] Full train   : {len(X_train_full)} rows\n"
        f"[data_loader] Low-resource : {len(X_train_lr)} rows "
        f"({cfg.low_resource_ratio*100:.0f}% of train)\n"
        f"[data_loader] Test set     : {len(X_test)} rows\n"
        f"[data_loader] Classes      : {class_names}"
    )

    return (
        X_train_lr, X_test,
        y_train_lr.reset_index(drop=True),
        y_test.reset_index(drop=True),
        feature_names,
        class_names,
        scaler,
    )
