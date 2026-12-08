from __future__ import annotations
"""
Customer cohort dynamics: acquisition, churn, value — per segment.

Modeled at cohort-aggregate level (active customer COUNT per segment per
day), not full agent-based simulation of every individual customer's
lifecycle. For a business at this scale (thousands of customers over 2
years), tracking individual-level state day-by-day buys us nothing the
aggregate compartmental model doesn't already give — it would just be
more computation for the same statistical properties. Individual
dim_client / fait_evt_client records are sampled from the aggregate flows
afterward (see entities.py) only because the relational schema (CDC 7.2)
requires row-level client records to exist as FK targets.

Compartmental update, run daily:
    active(t) = active(t-1) * (1 - taux_churn_journalier) + acquisitions(t)
acquisitions(t) ~ Poisson(taux_acquisition_jour)
"""

import numpy as np

from synthetic.config import SegmentParams


def daily_churn_rate(taux_churn_mensuel: float) -> float:
    """Converts a monthly churn probability into an equivalent daily rate
    (compounding), so cohort decay is smooth rather than a monthly cliff."""
    return 1 - (1 - taux_churn_mensuel) ** (1 / 30.0)


def simulate_cohort(n_days: int, params: SegmentParams, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Returns per-day arrays: new customers acquired, active customer count,
    and churned customer count for one segment."""
    daily_churn = daily_churn_rate(params.taux_churn_mensuel)

    acquisitions = rng.poisson(params.taux_acquisition_jour, size=n_days).astype(float)
    active = np.empty(n_days)
    churned = np.empty(n_days)

    active[0] = acquisitions[0]
    churned[0] = 0.0
    for t in range(1, n_days):
        churned[t] = active[t - 1] * daily_churn
        active[t] = active[t - 1] - churned[t] + acquisitions[t]

    return {"acquisitions": acquisitions, "active": active, "churned": churned}


def segment_revenue_contribution(cohort: dict[str, np.ndarray], params: SegmentParams) -> np.ndarray:
    """Expected daily revenue contribution from this segment's active base.
    Not every active customer transacts every day — we treat active*valeur
    as an expected-value contribution that engine.py then allocates across
    actual order events, rather than simulating a purchase probability per
    customer per day (same aggregate-vs-agent-based tradeoff as above)."""
    # Assume ~4% of active base transacts on a given day (retail cadence);
    # this constant is a simulation-realism knob, not a CDC-specified param.
    taux_transaction_jour = 0.04
    return cohort["active"] * taux_transaction_jour * params.valeur_moyenne_commande
