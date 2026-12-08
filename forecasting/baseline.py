from __future__ import annotations
"""
Naive baseline (CDC 5.4 Table 5.3): 'if ML < baseline -> do not deploy'.
A minimum quality floor every trained model must clear before being
considered for champion status. Seasonal-naive (value from 7 days ago,
repeated forward) rather than a plain last-value-repeated naive, since
our aggregate CA series has genuine weekly seasonality (Fourier features
exist for exactly this reason) -- a naive baseline that ignores known
weekly structure would be an artificially weak floor, making the ML
model look better than it honestly is.
"""

import numpy as np
import pandas as pd


def seasonal_naive_forecast(history: pd.Series, target_date: pd.Timestamp, horizon: int) -> float:
    """history: a date-indexed Series of ca_net, sorted. Walks back in
    7-day steps from the forecast date until landing on or before
    target_date (the last date we're actually allowed to know) -- this is
    what makes it a legitimate non-anticipating baseline made FROM
    target_date, not a lookup into data we wouldn't have yet."""
    forecast_date = target_date + pd.Timedelta(days=horizon)
    lookback_date = forecast_date
    while lookback_date > target_date:
        lookback_date -= pd.Timedelta(days=7)
    if lookback_date not in history.index:
        return np.nan
    return float(history.loc[lookback_date])


def seasonal_naive_series(history: pd.Series, target_dates: pd.Series, horizon: int) -> np.ndarray:
    return np.array([seasonal_naive_forecast(history, d, horizon) for d in target_dates])


def naive_in_sample_mae(history: pd.Series) -> float:
    """One-step (lag-1) naive MAE over the training series -- the standard
    MASE denominator (Hyndman & Koehler 2006)."""
    diffs = history.diff().abs().dropna()
    return float(diffs.mean())
