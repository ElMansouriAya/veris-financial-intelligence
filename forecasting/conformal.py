from __future__ import annotations
"""
Conformal calibration via Conformalized Quantile Regression (CQR) --
explicit, self-contained implementation.

CDC 5.4: 'intervalles avec garantie finie-sample -- obligatoire pour un
systeme de risque honnete'. Two confidence levels matter here:
  - 80% (p10/p90): matches serving.previsions' literal stored columns.
  - 90% (via separate q05/q95 models): O-01's explicit acceptance metric
    ('couverture conforme +/-2% a 90%') -- this is the one that actually
    gets checked against the CDC's own success criterion.

WHY NO MAPIE -- the additive CQR correction is a SINGLE scalar, the
conformal quantile of the conformity scores. When the base quantile
models already OVER-cover, that scalar is NEGATIVE and the band must be
NARROWED. MAPIE 1.4.1's ConformalizedQuantileRegressor did not honour
this on the upper side (verified empirically in this project: its upper
correction was not constant and was systematically wider, e.g. +7000/
+15000 on some folds, inflating coverage to 93-100% and failing O-01's
+/-2% band). We therefore compute the margin ourselves: it is a few
lines, fully auditable, and correct in both the under- and over-covering
regimes.
"""

import numpy as np
import pandas as pd


def _conformal_level(n: int, confidence_level: float) -> float:
    """Finite-sample conformal level ceil((n+1)(1-alpha)) / n, capped at 1."""
    alpha = 1.0 - confidence_level
    return min(1.0, float(np.ceil((n + 1) * (1 - alpha)) / n))


def get_calibration_margins(lower_model, upper_model, X_calib: pd.DataFrame, y_calib: pd.Series,
                             confidence_level: float) -> tuple[float, float]:
    """CQR additive margins (lower_margin, upper_margin), returned symmetric.

    Conformity score per calibration point:
        score_i = max(lower_i - y_i, y_i - upper_i)
    A point is covered by the widened interval [lower - q, upper + q] iff
    score_i <= q, so q = Quantile_level(scores) with level =
    ceil((n+1)(1-alpha))/n gives the finite-sample guarantee. If the raw
    interval already over-covers, the scores are mostly negative, q < 0,
    and the band is NARROWED -- exactly what we want for the short
    horizons that were over-covering.
    """
    lo = np.asarray(lower_model.predict(X_calib), dtype=float)
    up = np.asarray(upper_model.predict(X_calib), dtype=float)
    y = np.asarray(y_calib, dtype=float)
    scores = np.maximum(lo - y, y - up)
    level = _conformal_level(len(scores), confidence_level)
    ordered = np.sort(scores)
    k = int(np.ceil(level * len(ordered))) - 1
    k = min(max(k, 0), len(ordered) - 1)
    q = float(ordered[k])
    return -q, q
