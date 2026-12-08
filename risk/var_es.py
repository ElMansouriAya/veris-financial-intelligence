from __future__ import annotations
"""VaR/ES (CDC Table 5.4): computed from the Monte Carlo-simulated
distribution of cumulative (monthly) revenue, not from Phase 5's fixed
p10-p90 forecast quantiles -- those don't extend to the 1st/5th
percentiles VaR99/VaR95 need."""

import numpy as np


def value_at_risk(cumulative_revenue: np.ndarray, confidence: float) -> float:
    """VaR(95%) = 5th percentile; VaR(99%) = 1st percentile."""
    return float(np.percentile(cumulative_revenue, 100 * (1 - confidence)))


def expected_shortfall(cumulative_revenue: np.ndarray, confidence: float) -> float:
    """Mean of the worst (1-confidence) fraction of outcomes -- a coherent
    risk measure (CDC's own description), strictly <= VaR at the same
    confidence level by construction."""
    threshold = np.percentile(cumulative_revenue, 100 * (1 - confidence))
    tail = cumulative_revenue[cumulative_revenue <= threshold]
    return float(tail.mean()) if len(tail) > 0 else threshold
