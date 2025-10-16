#!/usr/bin/env python3
"""
Experiment runner for adaptive threshold evaluation.
Usage: python run_experiments.py --dataset nsl-kdd --model all --runs 5
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import sys
import os

# Add parent directory to path to import adaptive_threshold
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adaptive_threshold import AdaptiveThresholdClassifier, evaluate_model

def create_synthetic_cybersecurity_data(n_samples=10000, n_features=20, attack_ratio=0.1):
    """Create synthetic cybersecurity-like dataset with class imbalance."""
    np.random.seed(42)

    # Generate base features
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_redundant=0,
        n_informative=n_features,
        n_clusters_per_class=1,
        weights=[1-attack_ratio, attack_ratio],
        random_state=42
    )

    return X, y

def load_dataset(dataset_name):
    """Load specified dataset."""
    if dataset_name.lower() == 'synthetic':
        return create_synthetic_cybersecurity_data()
    elif dataset_name.lower() == 'nsl-kdd':
        # Placeholder for NSL-KDD loading
        print("Note: Using synthetic data. Add NSL-KDD loader here.")
        return create_synthetic_cybersecurity_data(n_samples=15000)
    elif dataset_name.lower() == 'cicids2017':
        # Placeholder for CICIDS2017 loading
        print("Note: Using synthetic data. Add CICIDS2017 loader here.")
        return create_synthetic_cybersecurity_data(n_samples=20000)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

def get_models():
    """Return dictionary of models to evaluate."""
    return {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
    }

def run_single_experiment(model_name, base_model, X_train, X_test, y_train, y_test, n_runs=5):
    """Run experiment for a single model."""
    print(f"Evaluating {model_name}...")

    # Create adaptive threshold classifier
    adaptive_model = AdaptiveThresholdClassifier(base_model, alpha=0.8)
    adaptive_model.fit(X_train, y_train)

    # Evaluate with multiple runs
    results = evaluate_model(adaptive_model, X_test, y_test, n_runs=n_runs)

    # Format results
    static_prec = results['static']['precision']
    adaptive_prec = results['adaptive']['precision']
    delta_prec = ((adaptive_prec[0] - static_prec[0]) / static_prec[0]) * 100

    return {
        'Model': model_name,
        'Static_Precision_Mean': static_prec[0],
        'Static_Precision_Std': static_prec[1],
        'Adaptive_Precision_Mean': adaptive_prec[0],
        'Adaptive_Precision_Std': adaptive_prec[1],
        'Delta_Precision_Percent': delta_prec,
        'Overhead_Percent': results['overhead_percent'],
        'Static_Recall_Mean': results['static']['recall'][0],
        'Adaptive_Recall_Mean': results['adaptive']['recall'][0],
        'Static_F1_Mean': results['static']['f1'][0],
        'Adaptive_F1_Mean': results['adaptive']['f1'][0]
    }

def main():
    parser = argparse.ArgumentParser(description='Run adaptive threshold experiments')
    parser.add_argument('--dataset', default='synthetic', 
                       choices=['synthetic', 'nsl-kdd', 'cicids2017'],
                       help='Dataset to use')
    parser.add_argument('--model', default='all',
                       help='Model to evaluate (all, RandomForest, XGBoost, LogisticRegression)')
    parser.add_argument('--runs', type=int, default=5,
                       help='Number of evaluation runs')
    parser.add_argument('--output', default='results.csv',
                       help='Output file for results')

    args = parser.parse_args()

    print(f"Running experiments with dataset: {args.dataset}, model: {args.model}, runs: {args.runs}")

    # Load data
    X, y = load_dataset(args.dataset)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"Dataset shape: {X.shape}, Attack ratio: {y.mean():.3f}")

    # Get models
    models = get_models()
    if args.model != 'all':
        if args.model in models:
            models = {args.model: models[args.model]}
        else:
            raise ValueError(f"Unknown model: {args.model}")

    # Run experiments
    all_results = []
    for model_name, base_model in models.items():
        result = run_single_experiment(
            model_name, base_model, X_train, X_test, y_train, y_test, args.runs
        )
        all_results.append(result)

    # Save results
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(args.output, index=False)

    print(f"\nResults saved to {args.output}")
    print("\nSummary:")
    print("=" * 80)

    # Print formatted table
    for _, row in df_results.iterrows():
        print(f"{row['Model']:<15} | Static: {row['Static_Precision_Mean']:.3f}±{row['Static_Precision_Std']:.3f} | "
              f"Adaptive: {row['Adaptive_Precision_Mean']:.3f}±{row['Adaptive_Precision_Std']:.3f} | "
              f"Δ: +{row['Delta_Precision_Percent']:.1f}% | Overhead: {row['Overhead_Percent']:.1f}%")

if __name__ == "__main__":
    main()
