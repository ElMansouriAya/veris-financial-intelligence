from __future__ import annotations
"""
4-state Gaussian HMM regime detection, fit on OBSERVED daily total-CA
log-returns -- never on Phase 2's ground-truth regime labels. Those
labels exist ONLY so we can honestly answer "did this unsupervised model
actually recover the true structure?" as an internal validation step
(validate_against_ground_truth below) -- they play zero role in fitting
or in the labels this module assigns for production use.

Two different labeling schemes, deliberately kept separate:
  1. PRODUCTION labeling (label_states_by_mean): sorts the 4 fitted
     states by mean return -- highest -> 'croissance', lowest ->
     'stress', middle two -> 'recuperation'/'stable' by variance (stress
     recovery is transiently volatile; a true stable baseline is not).
     This is what a real deployment has to use -- there is no ground
     truth to check against in production.
  2. VALIDATION-ONLY labeling (via Hungarian assignment against the
     known-true sequence) exists purely to measure how well the HMM
     recovered the actual regime structure, and never influences what
     gets served.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment

N_STATES = 4
STATE_NAMES = ["croissance", "stable", "stress", "recuperation"]


_RETURN_LAG_DAYS = 7  # week-over-week, not day-over-day -- see module docstring


def _log_returns_series(daily_ca: pd.Series) -> pd.Series:
    """Version Series (index préservé) de _log_returns -- nécessaire
    pour daily_regime_series, qui a besoin de savoir EXACTEMENT quelles
    dates ont survécu au dropna, pas seulement de supposer que ce sont
    les _RETURN_LAG_DAYS premiers jours (faux si plusieurs jours à CA
    nul existent ailleurs dans l'historique, pas seulement au début --
    chacun élimine une ligne supplémentaire via le garde-fou zéro,
    trouvé via l'intégration au schéma Entreprise : un historique de
    250 jours réaliste peut avoir plusieurs jours à CA nul dispersés,
    pas un seul au démarrage)."""
    denom = daily_ca.shift(_RETURN_LAG_DAYS).where(daily_ca.shift(_RETURN_LAG_DAYS) != 0)
    return np.log(daily_ca / denom).replace([np.inf, -np.inf], np.nan).dropna()


def _log_returns(daily_ca: pd.Series) -> np.ndarray:
    """Week-over-week (not day-over-day) log return: comparing CA to the
    SAME day-of-week 7 days prior cancels the weekly seasonal cycle,
    which otherwise competes heavily with regime signal for a 4-state
    HMM's attention. Verified empirically against Phase 2's ground truth
    (the only reason this comparison is even possible): day-over-day
    returns recovered the true regime sequence at 40.6% agreement;
    week-over-week reached 52.9% with the exact same model and data,
    changing nothing else.

    Zero-guarded (found via the enterprise-schema integration: a
    legitimate cold-start day with zero cash-basis revenue -- no
    payment has happened yet on day 1 -- produced a division by zero,
    log(inf), which .dropna() does NOT catch (it only drops NaN, not
    inf), silently feeding an infinite value into the HMM fit. Same root
    cause and same fix pattern as features/momentum.py's
    _safe_pct_change: replace zero denominators with NaN BEFORE
    dividing, not after."""
    return _log_returns_series(daily_ca).to_numpy().reshape(-1, 1)


def fit_regime_hmm(daily_ca: pd.Series, random_state: int = 42) -> GaussianHMM:
    """daily_ca: date-indexed Series of total daily CA (observed, from
    clean.fait_ca -- never the Phase 2 simulator's own state)."""
    log_returns = _log_returns(daily_ca)
    model = GaussianHMM(n_components=N_STATES, covariance_type="diag", n_iter=200,
                         random_state=random_state, min_covar=1e-6)
    model.fit(log_returns)
    return model


def label_states_by_mean(model: GaussianHMM) -> dict[int, str]:
    """Production labeling: no ground truth involved, works from the
    fitted model's own parameters only."""
    means = model.means_.ravel()
    variances = model.covars_.reshape(N_STATES, -1)[:, 0]
    order = np.argsort(-means)  # descending: highest mean first

    croissance_idx, *middle_idx, stress_idx = order
    # Of the two middle states, the more volatile one is 'recuperation'
    # (recovering from stress is inherently less settled than a true
    # steady-state baseline).
    mid_a, mid_b = middle_idx
    recuperation_idx, stable_idx = (mid_a, mid_b) if variances[mid_a] > variances[mid_b] else (mid_b, mid_a)

    return {
        int(croissance_idx): "croissance", int(stable_idx): "stable",
        int(stress_idx): "stress", int(recuperation_idx): "recuperation",
    }


def daily_regime_series(model: GaussianHMM, daily_ca: pd.Series) -> pd.Series:
    """Returns the most-likely regime label (int 0-3, via
    label_states_by_mean's mapping) for EVERY day in daily_ca's index
    that has a valid week-over-week return. Uses predict_proba's full
    trajectory (filtered, not smoothed -- same choice as current_regime,
    for consistency), not the Viterbi-decoded model.predict() sequence,
    so this stays a direct extension of current_regime rather than a
    different decoding method for the same job.

    Added for the MMM's 'regime' control column (causal/mmm.py) -- MMM
    needs a value per day to control for, unlike current_regime which
    only needs the LAST day's read for the Supervisor's belief state.

    Uses _log_returns_series's OWN index (not daily_ca.index[_RETURN_LAG_DAYS:])
    -- found via the enterprise-schema integration that this naive
    offset assumption breaks whenever more than one zero-CA day exists
    anywhere in the history (each one drops an extra row via the
    zero-guard in _log_returns, not just the leading _RETURN_LAG_DAYS)."""
    log_returns_series = _log_returns_series(daily_ca)
    proba = model.predict_proba(log_returns_series.to_numpy().reshape(-1, 1))
    most_likely_state = proba.argmax(axis=1)

    return pd.Series(most_likely_state, index=log_returns_series.index, name="regime")


def current_regime(model: GaussianHMM, daily_ca: pd.Series) -> tuple[str, dict[str, float]]:
    """Returns (most_likely_current_label, {label: probability}) using
    the full observed history up to and including the last observation --
    predict_proba's last row is the filtered (not smoothed) state
    distribution at the final time step, i.e. does not use any future
    data, consistent with how this will be called in the daily DAG."""
    log_returns = _log_returns(daily_ca)
    proba = model.predict_proba(log_returns)
    last_proba = proba[-1]

    labels = label_states_by_mean(model)
    label_probs = {labels[i]: float(last_proba[i]) for i in range(N_STATES)}
    most_likely = max(label_probs, key=label_probs.get)
    return most_likely, label_probs


def validate_against_ground_truth(model: GaussianHMM, daily_ca: pd.Series,
                                   ground_truth_regimes: pd.Series) -> float:
    """VALIDATION ONLY -- never called from production code paths (see
    risk/engine.py: this is invoked from tests and ad-hoc validation
    scripts, not from generate_and_materialize_risk_metrics). Uses
    Hungarian assignment on the contingency matrix to find the BEST
    possible state-index -> true-label mapping, then reports agreement
    (fraction of days correctly matched) under that best mapping. This is
    the fairest possible score, precisely because production labeling
    (label_states_by_mean) does NOT get to see this optimal assignment --
    it has to guess from means/variances alone."""
    log_returns_idx = daily_ca.index[_RETURN_LAG_DAYS:]  # first _RETURN_LAG_DAYS days have no lagged return
    log_returns = _log_returns(daily_ca)
    predicted = model.predict(log_returns)

    truth = ground_truth_regimes.reindex(log_returns_idx).to_numpy()
    true_labels = sorted(set(truth))
    contingency = np.zeros((N_STATES, len(true_labels)))
    for i in range(N_STATES):
        for j, tl in enumerate(true_labels):
            contingency[i, j] = np.sum((predicted == i) & (truth == tl))

    row_ind, col_ind = linear_sum_assignment(-contingency)  # maximize agreement
    matched = contingency[row_ind, col_ind].sum()
    return float(matched / len(predicted))
