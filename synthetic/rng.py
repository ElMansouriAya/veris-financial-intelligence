from __future__ import annotations
"""
Deterministic, per-component random streams.

CDC 11.4 requires every stochastic component to be reproducible from a
single seed. The naive approach — `np.random.seed(seed)` once, globally —
is fragile: adding a new component, or changing nb_produits, shifts how
many random draws happen before component X runs, silently changing
component X's output even though its own logic didn't change.

Fix: use numpy's SeedSequence.spawn() to derive independent, order-
insensitive child streams — one per named component. Adding a new
component or changing another component's draw count can NEVER affect
an unrelated component's output. This is the same pattern used by
scikit-learn / numpy's own parallel RNG recommendations, applied here for
reproducibility guarantees rather than parallelism.
"""

import numpy as np

# Fixed order — do NOT reorder existing entries (that would break
# reproducibility of already-generated datasets referenced in reports).
# Append new components to the end only.
_COMPONENT_ORDER = [
    "regimes",
    "seasonality",
    "marketing",
    "customers",
    "shocks",
    "sentiment",
    "costs",
    "entities",
    "noise",
    "orders",
]


class RngFactory:
    """Given one top-level seed, hands out an independent np.random.Generator
    per named component."""

    def __init__(self, seed: int):
        self._seed = seed
        root = np.random.SeedSequence(seed)
        children = root.spawn(len(_COMPONENT_ORDER))
        self._streams = {
            name: np.random.default_rng(child)
            for name, child in zip(_COMPONENT_ORDER, children)
        }

    def get(self, component: str) -> np.random.Generator:
        if component not in self._streams:
            raise KeyError(
                f"Unknown RNG component '{component}'. "
                f"Add it to _COMPONENT_ORDER in rng.py (append-only)."
            )
        return self._streams[component]
