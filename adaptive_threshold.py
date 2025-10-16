import time
import warnings
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")


class AdaptiveThresholdClassifier:
    """
    Adaptive threshold classifier using EMA-based threshold adaptation.

    Parameters
    ----------
    base_model : sklearn-like estimator
        Fitted or to-be-fitted base classifier supporting predict_proba or decision_function.
    alpha : float, default=0.8
        EMA smoothing parameter (0 < alpha < 1).
    initial_threshold : float, default=0.5
        Initial decision threshold.
    reset_threshold : bool, default=True
        If True, reset current threshold to initial_threshold on each predict_adaptive call.
    """

    def __init__(self, base_model, alpha=0.8, initial_threshold=0.5, reset_threshold=True):
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 <= initial_threshold <= 1.0):
            raise ValueError("initial_threshold must be in [0, 1]")

        self.base_model = base_model
        self.alpha = alpha
        self.initial_threshold = initial_threshold
        self.reset_threshold = reset_threshold

        self.current_threshold = float(initial_threshold)
        self.threshold_history = []

    def fit(self, X, y):
        """Fit the base model."""
        self.base_model.fit(X, y)
        return self

    def _proba(self, X):
        """Get positive-class probabilities from base_model with fallbacks."""
        if hasattr(self.base_model, "predict_proba"):
            p = self.base_model.predict_proba(X)
            if p.ndim == 2 and p.shape[1] >= 2:
                return p[:, 1]
            # If binary but single column returned, assume already positive prob
            return p.ravel()
        if hasattr(self.base_model, "decision_function"):
            from scipy.special import expit
            return expit(self.base_model.decision_function(X))
        # Fallback: use predict and cast to float
        return self.base_model.predict(X).astype(float)

    def predict_static(self, X, threshold=None):
        """Predict with a static threshold."""
        thr = self.initial_threshold if threshold is None else float(threshold)
        proba = self._proba(X)
        return (proba > thr).astype(int)

    def predict_adaptive(self, X, return_thresholds=False, warmup_steps=0):
        """
        Predict with EMA-adapted threshold.

        Parameters
        ----------
        return_thresholds : bool
            If True, also return the thresholds used per sample.
        warmup_steps : int
            For the first k samples, use static threshold for decisions while EMA updates in background.
        """
        if self.reset_threshold:
            self.current_threshold = float(self.initial_threshold)

        proba = self._proba(X)
        preds = np.zeros_like(proba, dtype=int)
        thresholds = np.zeros_like(proba, dtype=float)

        thr = self.current_threshold
        alpha = self.alpha

        for i, p in enumerate(proba):
            # Update EMA on observed probability
            thr = alpha * p + (1 - alpha) * thr
            thresholds[i] = thr
            # Decision
            if i < warmup_steps:
                preds[i] = 1 if p > self.initial_threshold else 0
            else:
                preds[i] = 1 if p > thr else 0

        self.current_threshold = float(thr)
        self.threshold_history = thresholds.tolist()

        if return_thresholds:
            return preds, thresholds
        return preds


def evaluate_model(model, X_test, y_test, n_runs=5):
    """
    Compare static vs adaptive thresholding by repeated timing and metrics.
    Returns a dict with means/stds and overhead percent.
    """
    static_precision, static_recall, static_f1, static_times = [], [], [], []
    adaptive_precision, adaptive_recall, adaptive_f1, adaptive_times = [], [], [], []

    # Precompute probabilities once for static thresholding
    # If model is wrapper, access its base_model
    base_model = getattr(model, "base_model", model)

    # To compare fair timing, measure static once per run too
    for _ in range(n_runs):
        # Static
        t0 = time.perf_counter()
        static_pred = model.predict_static(X_test, threshold=model.initial_threshold)
        t1 = time.perf_counter()
        static_times.append(t1 - t0)

        static_precision.append(precision_score(y_test, static_pred, zero_division=0))
        static_recall.append(recall_score(y_test, static_pred, zero_division=0))
        static_f1.append(f1_score(y_test, static_pred, zero_division=0))

        # Adaptive
        t0 = time.perf_counter()
        adaptive_pred = model.predict_adaptive(X_test, return_thresholds=False, warmup_steps=0)
        t1 = time.perf_counter()
        adaptive_times.append(t1 - t0)

        adaptive_precision.append(precision_score(y_test, adaptive_pred, zero_division=0))
        adaptive_recall.append(recall_score(y_test, adaptive_pred, zero_division=0))
        adaptive_f1.append(f1_score(y_test, adaptive_pred, zero_division=0))

    static_precision = np.array(static_precision)
    static_recall = np.array(static_recall)
    static_f1 = np.array(static_f1)
    static_times = np.array(static_times)

    adaptive_precision = np.array(adaptive_precision)
    adaptive_recall = np.array(adaptive_recall)
    adaptive_f1 = np.array(adaptive_f1)
    adaptive_times = np.array(adaptive_times)

    mean_static_time = max(static_times.mean(), 1e-12)
    overhead_percent = ((adaptive_times.mean() - mean_static_time) / mean_static_time) * 100.0

    return {
        "static": {
            "precision_mean": float(static_precision.mean()),
            "precision_std": float(static_precision.std(ddof=1)) if static_precision.size > 1 else 0.0,
            "recall_mean": float(static_recall.mean()),
            "recall_std": float(static_recall.std(ddof=1)) if static_recall.size > 1 else 0.0,
            "f1_mean": float(static_f1.mean()),
            "f1_std": float(static_f1.std(ddof=1)) if static_f1.size > 1 else 0.0,
            "time_mean": float(static_times.mean()),
            "time_std": float(static_times.std(ddof=1)) if static_times.size > 1 else 0.0,
        },
        "adaptive": {
            "precision_mean": float(adaptive_precision.mean()),
            "precision_std": float(adaptive_precision.std(ddof=1)) if adaptive_precision.size > 1 else 0.0,
            "recall_mean": float(adaptive_recall.mean()),
            "recall_std": float(adaptive_recall.std(ddof=1)) if adaptive_recall.size > 1 else 0.0,
            "f1_mean": float(adaptive_f1.mean()),
            "f1_std": float(adaptive_f1.std(ddof=1)) if adaptive_f1.size > 1 else 0.0,
            "time_mean": float(adaptive_times.mean()),
            "time_std": float(adaptive_times.std(ddof=1)) if adaptive_times.size > 1 else 0.0,
        },
        "overhead_percent": float(overhead_percent),
    }
