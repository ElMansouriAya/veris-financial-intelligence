from __future__ import annotations
"""
Markov regime simulator.

IMPORTANT: this produces the GROUND TRUTH regime path. It is exported
separately (see export.py) and must never be joined into the feature
pipeline (Phase 4) — Phase 6's HMM is supposed to *recover* this signal
from noisy revenue data. Leaking it as a feature would make regime
detection trivial and defeat the point of having it as a portfolio piece.
"""

import numpy as np

from synthetic.config import RegimeParams


def simulate_regime_path(n_days: int, params: RegimeParams, rng: np.random.Generator) -> list[str]:
    """Forward-simulates the hidden Markov chain for n_days, starting in 'stable'."""
    states = params.etats
    start_idx = states.index("stable")
    transition = np.array(params.matrice_transition)

    path_idx = np.empty(n_days, dtype=int)
    path_idx[0] = start_idx
    for t in range(1, n_days):
        probs = transition[path_idx[t - 1]]
        path_idx[t] = rng.choice(len(states), p=probs)

    return [states[i] for i in path_idx]


def regime_ca_multipliers(regime_path: list[str], params: RegimeParams) -> np.ndarray:
    """Maps each day's regime to its CA multiplier."""
    return np.array([params.multiplicateur_ca[r] for r in regime_path])
