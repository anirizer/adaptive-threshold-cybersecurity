#!/usr/bin/env python3
"""
Experiment runner for adaptive threshold evaluation.

Usage examples:
  python run_experiments.py --dataset synthetic --model all --runs 5
  python run_experiments.py --dataset synthetic --model rf --runs 3
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from adaptive_threshold import AdaptiveThresholdClassifier, evaluate_model  # noqa: E402


def create_synthetic_cybersecurity_data(n_samples=10000, n_features=20, attack_ratio=0.1, random_state=42):
    """Create synthetic cybersecurity-like dataset with class imbalance."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=1,
        weights=[1 - attack_ratio, attack_ratio],
        class_sep=1.5,
        flip_y=0.01,
        random_state=random_state
    )
    return X, y


def build_models():
    """Return a dictionary of base models."""
    models = {
        "lr": LogisticRegression(solver="lbfgs", max_iter=200),
        "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        "xgb": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
            use_label_encoder=False
        )
    }
    return models


def run_single_experiment(model_name, base_model, X, y, runs=5, test_size=0.3, random_state=42):
    """Train a base model and compare static vs adaptive thresholding."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Fit base model once
    base_model.fit(X_train, y_train)

    # Wrap with adaptive
    adaptive = AdaptiveThresholdClassifier(
        base_model=base_model,
        alpha=0.8,
        initial_threshold=0.5,
        reset_threshold=True
    )

    results = evaluate_model(adaptive, X_test, y_test, n_runs=runs)

    # Human-friendly head report (optional)
    try:
        proba = base_model.predict_proba(X_test)[:, 1]
    except Exception:
        # Fallback: decision_function or predict
        if hasattr(base_model, "decision_function"):
            from scipy.special import expit
            proba = expit(base_model.decision_function(X_test))
        else:
            proba = base_model.predict(X_test).astype(float)

    static_preds = (proba > 0.5).astype(int)
    report = classification_report(y_test, static_preds, zero_division=0)
    print(f"\n=== {model_name.upper()} static threshold @0.5 report ===\n{report}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Adaptive threshold experiments")
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic"],
        help="Dataset to use"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "lr", "rf", "xgb"],
        help="Which model to run"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of repeated runs for timing/metrics"
    )
    args = parser.parse_args()

    # Load or create data
    if args.dataset == "synthetic":
        X, y = create_synthetic_cybersecurity_data()
    else:
        raise ValueError("Unsupported dataset option")

    models = build_models()

    to_run = models.keys() if args.model == "all" else [args.model]

    all_results = {}
    for name in to_run:
        print(f"\n--- Running model: {name} ---")
        res = run_single_experiment(name, models[name], X, y, runs=args.runs)
        all_results[name] = res
        # Present concise summary
        print(f"Static P/R/F1 (mean±std): "
              f"{res['static']['precision_mean']:.3f}±{res['static']['precision_std']:.3f} / "
              f"{res['static']['recall_mean']:.3f}±{res['static']['recall_std']:.3f} / "
              f"{res['static']['f1_mean']:.3f}±{res['static']['f1_std']:.3f}")
        print(f"Adaptive P/R/F1 (mean±std): "
              f"{res['adaptive']['precision_mean']:.3f}±{res['adaptive']['precision_std']:.3f} / "
              f"{res['adaptive']['recall_mean']:.3f}±{res['adaptive']['recall_std']:.3f} / "
              f"{res['adaptive']['f1_mean']:.3f}±{res['adaptive']['f1_std']:.3f}")
        print(f"Overhead (%): {res['overhead_percent']:.2f}")

    # Save results to CSV
    rows = []
    for name, res in all_results.items():
        rows.append({
            "model": name,
            "static_precision_mean": res["static"]["precision_mean"],
            "static_recall_mean": res["static"]["recall_mean"],
            "static_f1_mean": res["static"]["f1_mean"],
            "adaptive_precision_mean": res["adaptive"]["precision_mean"],
            "adaptive_recall_mean": res["adaptive"]["recall_mean"],
            "adaptive_f1_mean": res["adaptive"]["f1_mean"],
            "overhead_percent": res["overhead_percent"]
        })
    df = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_summary.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
