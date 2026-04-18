"""
model.py
--------
Defines and trains the classifier suite used in the comparative evaluation.

Each model is trained twice:
  - Baseline  : low-resource real data only
  - Augmented : low-resource real data + LLM-style synthetic data
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import Config


def get_models(cfg: Config) -> dict:
    """
    Return a dictionary of model name → unfitted sklearn estimator.

    Three lightweight classifiers are used:
      - Logistic Regression  : strong linear baseline
      - Decision Tree        : interpretable, non-linear
      - Random Forest        : ensemble, best expected performance
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=cfg.random_seed,
            solver="lbfgs",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=cfg.random_seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=cfg.random_seed,
        ),
    }


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: Config,
    label: str = "",
) -> dict:
    """
    Fit all models on the provided training data.

    Parameters
    ----------
    X_train : training features
    y_train : training labels
    cfg     : experiment config
    label   : optional string tag for logging (e.g. 'baseline' / 'augmented')

    Returns
    -------
    fitted : dict[model_name → fitted estimator]
    """
    models = get_models(cfg)
    fitted = {}
    tag = f"[{label}]" if label else ""

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        fitted[name] = clf
        print(f"  {tag} Trained: {name}")

    return fitted
