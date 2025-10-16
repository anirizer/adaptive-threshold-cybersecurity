
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import time
import warnings
warnings.filterwarnings('ignore')

class AdaptiveThresholdClassifier:
    """
    Adaptive threshold classifier using EMA-based threshold adaptation.

    Parameters:
    -----------
    base_model : sklearn classifier
        Base ML model to use for predictions
    alpha : float, default=0.8
        EMA smoothing parameter (0 < alpha < 1)
    initial_threshold : float, default=0.5
        Initial threshold value
    """

    def __init__(self, base_model, alpha=0.8, initial_threshold=0.5):
        self.base_model = base_model
        self.alpha = alpha
        self.initial_threshold = initial_threshold
        self.threshold_history = []
        self.current_threshold = initial_threshold

    def fit(self, X, y):
        """Fit the base model."""
        self.base_model.fit(X, y)
        return self

    def predict_proba(self, X):
        """Get prediction probabilities from base model."""
        return self.base_model.predict_proba(X)

    def predict_adaptive(self, X, return_thresholds=False):
        """
        Make predictions with adaptive threshold.

        Parameters:
        -----------
        X : array-like
            Input features
        return_thresholds : bool, default=False
            Whether to return threshold history

        Returns:
        --------
        predictions : array
            Binary predictions
        thresholds : array (optional)
            Threshold values used for each prediction
        """
        probabilities = self.predict_proba(X)[:, 1]  # Get positive class probabilities
        predictions = []
        thresholds = []

        # Reset threshold for new prediction sequence
        self.current_threshold = self.initial_threshold

        for prob in probabilities:
            # Update threshold using EMA
            self.current_threshold = self.alpha * self.current_threshold + (1 - self.alpha) * prob

            # Make prediction
            prediction = 1 if prob > self.current_threshold else 0

            predictions.append(prediction)
            thresholds.append(self.current_threshold)

        self.threshold_history = thresholds

        if return_thresholds:
            return np.array(predictions), np.array(thresholds)
        return np.array(predictions)

    def predict_static(self, X, threshold=0.5):
        """Make predictions with static threshold for comparison."""
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities > threshold).astype(int)

def evaluate_model(model, X_test, y_test, n_runs=5):
    """
    Evaluate model performance with multiple runs.

    Returns mean and std of precision, recall, f1 for both static and adaptive methods.
    """
    static_precision, static_recall, static_f1 = [], [], []
    adaptive_precision, adaptive_recall, adaptive_f1 = [], [], []
    static_times, adaptive_times = [], []

    for run in range(n_runs):
        # Static threshold evaluation
        start_time = time.time()
        static_pred = model.predict_static(X_test)
        static_time = time.time() - start_time

        static_precision.append(precision_score(y_test, static_pred))
        static_recall.append(recall_score(y_test, static_pred))
        static_f1.append(f1_score(y_test, static_pred))
        static_times.append(static_time)

        # Adaptive threshold evaluation
        start_time = time.time()
        adaptive_pred = model.predict_adaptive(X_test)
        adaptive_time = time.time() - start_time

        adaptive_precision.append(precision_score(y_test, adaptive_pred))
        adaptive_recall.append(recall_score(y_test, adaptive_pred))
        adaptive_f1.append(f1_score(y_test, adaptive_pred))
        adaptive_times.append(adaptive_time)

    # Calculate overhead percentage
    overhead = ((np.mean(adaptive_times) - np.mean(static_times)) / np.mean(static_times)) * 100

    results = {
        'static': {
            'precision': (np.mean(static_precision), np.std(static_precision)),
            'recall': (np.mean(static_recall), np.std(static_recall)),
            'f1': (np.mean(static_f1), np.std(static_f1))
        },
        'adaptive': {
            'precision': (np.mean(adaptive_precision), np.std(adaptive_precision)),
            'recall': (np.mean(adaptive_recall), np.std(adaptive_recall)),
            'f1': (np.mean(adaptive_f1), np.std(adaptive_f1))
        },
        'overhead_percent': overhead
    }

    return results

# Example usage and demo
if __name__ == "__main__":
    print("Adaptive Threshold Classifier Demo")
    print("=" * 40)

    # Generate synthetic cybersecurity data for demo
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    # Create features that simulate network traffic characteristics
    X = np.random.randn(n_samples, n_features)

    # Create labels with class imbalance (typical for cybersecurity)
    # 90% normal traffic, 10% attacks
    y = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])

    # Add some correlation between features and labels
    attack_indices = np.where(y == 1)[0]
    X[attack_indices, :3] += 2  # Attacks have higher values in first 3 features

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Test different models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42)
    }

    results_table = []

    for model_name, base_model in models.items():
        print(f"\nEvaluating {model_name}...")

        # Create adaptive threshold classifier
        adaptive_model = AdaptiveThresholdClassifier(base_model, alpha=0.8)
        adaptive_model.fit(X_train, y_train)

        # Evaluate with multiple runs
        results = evaluate_model(adaptive_model, X_test, y_test, n_runs=5)

        # Store results for table
        static_prec = results['static']['precision']
        adaptive_prec = results['adaptive']['precision']
        delta_prec = ((adaptive_prec[0] - static_prec[0]) / static_prec[0]) * 100

        results_table.append({
            'Model': model_name,
            'Static Precision': f"{static_prec[0]:.3f}±{static_prec[1]:.3f}",
            'Adaptive Precision': f"{adaptive_prec[0]:.3f}±{adaptive_prec[1]:.3f}",
            'ΔPrecision (%)': f"+{delta_prec:.1f}",
            'Overhead (%)': f"{results['overhead_percent']:.1f}"
        })

    # Print results table
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    df_results = pd.DataFrame(results_table)
    print(df_results.to_string(index=False))

    print("\nNote: Results may vary due to synthetic data.")
    print("For real evaluation, use NSL-KDD or CICIDS2017 datasets.")
