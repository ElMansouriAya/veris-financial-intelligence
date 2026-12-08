from __future__ import annotations
"""
CDC 5.4 evaluation protocol: MASE (accuracy vs naive), CRPS (full
distribution quality), Winkler Score (interval sharpness), Coverage at
80/90/95%.
"""

import numpy as np


def mase(y_true: np.ndarray, y_pred: np.ndarray, naive_in_sample_mae: float) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler 2006). < 1.0 means
    the model beats a naive one-step forecast; CDC's O-01 threshold is
    < 0.8 -- a real, not token, improvement margin."""
    mae = np.mean(np.abs(y_true - y_pred))
    if naive_in_sample_mae == 0:
        return np.inf if mae > 0 else 0.0
    return float(mae / naive_in_sample_mae)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def crps_from_quantiles(y_true: np.ndarray, quantile_preds: dict) -> float:
    """CRPS approximated from a finite quantile grid: CRPS ~= 2 * average
    pinball loss across quantile levels (standard approximation when a
    full predictive CDF isn't available -- see Gneiting & Raftery 2007).
    More quantile levels = a tighter approximation; we use the 7 levels
    already trained (0.05..0.95) rather than requiring a separate,
    denser grid solely for this metric."""
    losses = [pinball_loss(y_true, preds, q) for q, preds in quantile_preds.items()]
    return float(2 * np.mean(losses))


def winkler_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, confidence_level: float) -> float:
    """Winkler/interval score: rewards narrow intervals, penalizes misses
    proportionally to how far outside the interval the actual fell and
    inversely to alpha (a miss on a 95% interval is penalized harder than
    the same miss on an 80% interval, since it should have been wider)."""
    alpha = 1 - confidence_level
    width = upper - lower
    below = y_true < lower
    above = y_true > upper

    score = width.copy().astype(float)
    score[below] += (2 / alpha) * (lower[below] - y_true[below])
    score[above] += (2 / alpha) * (y_true[above] - upper[above])
    return float(np.mean(score))


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def coverage_within_tolerance(empirical: float, target: float, tolerance: float = 0.02) -> bool:
    """CDC O-01's exact acceptance test: coverage within +/-2% of the
    target confidence level (e.g. 88-92% for a 90% target)."""
    return abs(empirical - target) <= tolerance
