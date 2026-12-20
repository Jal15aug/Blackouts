"""Evaluation metrics for rooftop solar generation prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / denom)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute overall and zero-vs-active segmented regression metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    metrics = {
        "wape": wape(y_true, y_pred),
        "wape_pct": wape(y_true, y_pred) * 100.0,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

    pos_mask = y_true > 0
    zero_mask = ~pos_mask

    if pos_mask.any():
        metrics["active_rows"] = int(pos_mask.sum())
        metrics["active_mae"] = float(mean_absolute_error(y_true[pos_mask], y_pred[pos_mask]))
        metrics["active_wape_pct"] = wape(y_true[pos_mask], y_pred[pos_mask]) * 100.0
    if zero_mask.any():
        metrics["zero_rows"] = int(zero_mask.sum())
        metrics["zero_mae"] = float(mean_absolute_error(y_true[zero_mask], y_pred[zero_mask]))

    return metrics
