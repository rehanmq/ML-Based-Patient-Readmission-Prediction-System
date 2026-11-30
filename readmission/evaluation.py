"""Metrics for an imbalanced binary outcome and a limited review queue."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def validation_threshold(scores, review_fraction: float) -> float:
    if not 0 < review_fraction < 1:
        raise ValueError("Review fraction must be between zero and one.")
    return float(np.quantile(scores, 1 - review_fraction, method="higher"))


def evaluate(y, scores, threshold: float) -> dict:
    y = np.asarray(y)
    scores = np.asarray(scores)
    flagged = scores >= threshold
    positives = y == 1
    true_positives = int((flagged & positives).sum())
    return {
        "encounters": len(y),
        "positive_rate": float(positives.mean()),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
        "flagged_fraction": float(flagged.mean()),
        "flagged_count": int(flagged.sum()),
        "flagged_precision": true_positives / int(flagged.sum()) if flagged.any() else None,
        "flagged_recall": true_positives / int(positives.sum()),
        "true_positives": true_positives,
    }


def calibration_bins(y, scores, bins=10) -> list[dict]:
    y = np.asarray(y)
    scores = np.asarray(scores)
    results = []
    edges = np.unique(np.quantile(scores, np.linspace(0, 1, bins + 1)))
    for bucket in np.unique(np.searchsorted(edges[1:-1], scores, side="right")):
        matching = np.searchsorted(edges[1:-1], scores, side="right") == bucket
        results.append({
            "encounters": int(matching.sum()),
            "mean_predicted_probability": float(scores[matching].mean()),
            "observed_readmission_rate": float(y[matching].mean()),
        })
    return results
