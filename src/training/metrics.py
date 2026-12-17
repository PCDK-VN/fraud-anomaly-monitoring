from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


def find_threshold_for_max_fpr(
    y_true: ArrayLike,
    y_scores: ArrayLike,
    max_fpr: float,
) -> float:
    """Find the decision threshold maximizing Recall while keeping FPR <= max_fpr."""
    if not 0.0 < max_fpr < 1.0:
        raise ValueError(f"max_fpr must be strictly between 0 and 1, got {max_fpr}")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)

    fpr, tpr, thresholds = roc_curve(y_true_arr, y_scores_arr)
    valid_indices = np.where(fpr <= max_fpr)[0]
    if len(valid_indices) == 0:
        return float(np.max(y_scores_arr) + 1e-6)

    best_idx = valid_indices[int(np.argmax(tpr[valid_indices]))]
    threshold = float(thresholds[best_idx])

    if not np.isfinite(threshold):
        return float(np.max(y_scores_arr) + 1e-6)
    return threshold


def _recall_at_fpr(y_true_arr: np.ndarray, y_scores_arr: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true_arr, y_scores_arr)
    valid_indices = np.where(fpr <= max_fpr)[0]
    if len(valid_indices) == 0:
        return 0.0
    return float(np.max(tpr[valid_indices]))


def evaluate_scores(
    y_true: ArrayLike,
    y_scores: ArrayLike,
    threshold: float,
) -> dict[str, float]:
    """Compute fraud-domain metrics and confusion matrix counts at a calibrated threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)
    y_pred = (y_scores_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_scores_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_scores_arr)),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "recall_at_1pct_fpr": _recall_at_fpr(y_true_arr, y_scores_arr, max_fpr=0.01),
        "recall_at_5pct_fpr": _recall_at_fpr(y_true_arr, y_scores_arr, max_fpr=0.05),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }
