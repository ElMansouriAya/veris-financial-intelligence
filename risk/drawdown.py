from __future__ import annotations
"""
Drawdown (CDC Table 5.4): (CA courant - pic glissant) / pic glissant.
Purely a historical, observed-data calculation -- no Monte Carlo
involved. 'Pic glissant' (rolling peak) means the running maximum of
observed CA up to and including each day, which is inherently
non-anticipating (a running max can't see the future by construction).
"""

import numpy as np
import pandas as pd


def drawdown_series(daily_ca: pd.Series) -> pd.Series:
    """Returns the drawdown at every historical day: negative or zero,
    0 meaning 'at an all-time high as of that day'."""
    running_peak = daily_ca.cummax()
    return (daily_ca - running_peak) / running_peak


def max_drawdown(daily_ca: pd.Series) -> float:
    return float(drawdown_series(daily_ca).min())


def current_drawdown(daily_ca: pd.Series) -> float:
    return float(drawdown_series(daily_ca).iloc[-1])


def drawdown_duration_days(daily_ca: pd.Series) -> float | None:
    """Average number of days between a peak and the CA's return to that
    peak, across all completed drawdown episodes in the observed history.
    Returns None if the series never actually recovered from a drawdown
    (still under water as of the last observation) or never drew down at
    all -- an undefined average, not a fabricated zero."""
    running_peak = daily_ca.cummax()
    at_peak = (daily_ca >= running_peak).to_numpy()

    durations = []
    peak_idx = 0
    in_drawdown = False
    for i in range(len(daily_ca)):
        if at_peak[i]:
            if in_drawdown:
                durations.append(i - peak_idx)
            peak_idx = i
            in_drawdown = False
        else:
            in_drawdown = True

    return float(np.mean(durations)) if durations else None
