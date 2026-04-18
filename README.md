# LLM-Generated Synthetic Tabular Data for Low-Resource Classification

> **Research question:** Does augmenting a small, low-resource training set with
> LLM-style synthetic tabular data improve downstream classification performance?

---

## Overview

This project implements a complete experimental pipeline that:

1. Simulates a **low-resource tabular classification** setting by sub-sampling
   a standard dataset (35% of training data by default).
2. Generates **statistically plausible synthetic rows** using a prompt-inspired
   parametric generator (offline, deterministic, no API key required).
3. Trains three classical ML classifiers on **(a) real data only** and
   **(b) real + synthetic data**.
4. Compares performance on a held-out test set using standard classification
   metrics and publication-ready figures.

---

## Project Structure

```
.
├── main.py                  # Experiment entry point (CLI)
├── config.py                # Centralised configuration dataclass
├── data_loader.py           # Dataset loading + low-resource split
├── synthetic_generator.py   # LLM-style synthetic data generation
├── model.py                 # Classifier definitions + training
├── evaluation.py            # Metrics, confusion matrices, bar charts
├── utils.py                 # Shared helpers
├── requirements.txt
├── README.md
├── data/
│   └── synthetic_samples.csv      # Generated after first run
├── results/
│   ├── metrics_comparison.csv     # Full metrics table
│   └── delta_summary.csv          # Augmentation impact (Δ)
└── plots/
    ├── confusion_matrices.png
    └── f1_comparison.png
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run with defaults
python main.py
```

---

## CLI Options

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `breast_cancer` | `breast_cancer`, `wine`, or `iris` |
| `--low_resource_ratio` | `0.35` | Fraction of training data retained |
| `--test_size` | `0.25` | Test split fraction |
| `--n_synthetic` | `150` | Number of synthetic rows to generate |
| `--noise_std` | `0.08` | Gaussian noise scale for generation |
| `--seed` | `42` | Global random seed |
| `--data_dir` | `data` | Output directory for synthetic CSV |
| `--results_dir` | `results` | Output directory for metric CSVs |
| `--plots_dir` | `plots` | Output directory for figures |

**Examples:**

```bash
# Low-resource scenario with wine dataset
python main.py --dataset wine --low_resource_ratio 0.3 --n_synthetic 200

# Stress-test with very few real samples
python main.py --low_resource_ratio 0.2 --n_synthetic 300 --seed 7
```

---

## Outputs

| File | Description |
|---|---|
| `data/synthetic_samples.csv` | All generated synthetic rows with labels |
| `results/metrics_comparison.csv` | Accuracy / Precision / Recall / F1 per model × condition |
| `results/delta_summary.csv` | Per-model improvement (Augmented − Baseline) |
| `plots/confusion_matrices.png` | Confusion matrix grid (models × conditions) |
| `plots/f1_comparison.png` | Grouped bar chart of macro-F1 scores |

---

## Synthetic Generation Design

Rather than calling an external LLM, the generator replicates the *intended
behaviour* of a structured prompt ("generate N realistic rows for class C with
these statistics") through three steps:

1. **Bootstrap resampling** – draw base rows from the real training data
2. **Calibrated Gaussian perturbation** – add class-aware noise proportional
   to feature standard deviations
3. **Domain clipping** – enforce observed `[min, max]` bounds per feature

This produces samples that are:
- distributionally similar to the real data
- class-proportionally balanced
- always within the plausible feature domain
- fully deterministic given a fixed seed

---

## Classifiers

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline; `lbfgs` solver, max_iter=1000 |
| Decision Tree | Interpretable; max_depth=5 |
| Random Forest | Ensemble; 100 trees, max_depth=6 |

All models are evaluated on the same held-out test set under identical
preprocessing (StandardScaler fit on low-resource train only).

---

## Academic Context

This prototype is designed to support a research write-up exploring:

- The impact of **data scarcity** on classifier generalisation
- Whether **synthetic augmentation** can compensate for limited labelled data
- The trade-off between synthetic sample count and downstream performance

Key terms: *low-resource setting*, *synthetic augmentation*, *downstream
classification performance*, *data scarcity*, *comparative evaluation*.
