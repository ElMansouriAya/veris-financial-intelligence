from __future__ import annotations
"""
Baseline CA: linear trend x multiplicative seasonality (Fourier, 3 harmonics).

Two periods are modeled — weekly (retail traffic patterns: weekday vs
weekend) and annual (seasonal business cycles) — since real revenue series
exhibit both, and Phase 3's feature engineering (CDC 5.3, 'Fourier sin/cos
pour cycles hebdo et mensuel') expects both to be present for the model to
have something to learn.
"""

import numpy as np


def trend_component(n_days: int, pente_tendance: float) -> np.ndarray:
    t = np.arange(n_days)
    return 1.0 + pente_tendance * t


def fourier_seasonality(n_days: int, amplitude: float, rng: np.random.Generator,
                         n_harmonics: int = 3) -> np.ndarray:
    """Multiplicative seasonal factor, mean ~1.0, combining weekly (period=7)
    and annual (period=365.25) cycles. Harmonic weights are drawn from the
    'seasonality' RNG stream (see rng.py) so the seasonal *shape* is itself
    reproducible from the top-level seed, per CDC 11.4."""
    t = np.arange(n_days)

    seasonal = np.zeros(n_days)
    for period in (7, 365.25):
        for k in range(1, n_harmonics + 1):
            a_k = rng.uniform(0.3, 1.0) / k  # higher harmonics contribute less
            b_k = rng.uniform(0.3, 1.0) / k
            seasonal += a_k * np.sin(2 * np.pi * k * t / period) + b_k * np.cos(2 * np.pi * k * t / period)

    # Normalize so amplitude is comparable across configs regardless of harmonic count
    seasonal = seasonal / np.max(np.abs(seasonal))
    return 1.0 + amplitude * seasonal


def baseline_ca(n_days: int, ca_mensuel_base: float, rng: np.random.Generator,
                 pente_tendance: float = 0.0003, amplitude_saisonnalite: float = 0.18) -> np.ndarray:
    """Daily baseline CA before regime/marketing/shock/noise effects."""
    daily_base = ca_mensuel_base / 30.0
    trend = trend_component(n_days, pente_tendance)
    seasonality = fourier_seasonality(n_days, amplitude_saisonnalite, rng)
    return daily_base * trend * seasonality
