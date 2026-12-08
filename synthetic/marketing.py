from __future__ import annotations
"""
Marketing effect: Adstock (temporal carryover) feeding a Hill saturation
curve (diminishing returns), per channel — CDC Table 5.1 and section 6
('Transformation Adstock... Fonction Hill... doubler le budget ne double
pas les leads').

Adstock:  a(t) = spend(t) + lambda * a(t-1)          [geometric carryover]
Hill:     response(x) = beta * x^alpha / (x^alpha + K^alpha)

K (half-saturation point) isn't in the CDC's param table explicitly, but
without it every channel saturates at an arbitrary, config-independent
spend level. We derive K from the channel's own average daily spend so
'saturation' means something consistent regardless of business size —
a $250k/month business and a $2.5M/month business both see their channels
start saturating around 2-3x their typical daily spend, not at some fixed
absolute euro figure.
"""

import numpy as np

from synthetic.config import ChannelParams


def adstock(spend: np.ndarray, lambda_saturation: float) -> np.ndarray:
    """Geometric carryover: today's effective spend = today's spend +
    decayed memory of past spend."""
    out = np.empty_like(spend, dtype=float)
    out[0] = spend[0]
    for t in range(1, len(spend)):
        out[t] = spend[t] + lambda_saturation * out[t - 1]
    return out


def hill_response(adstocked_spend: np.ndarray, params: ChannelParams, k_half_saturation: float) -> np.ndarray:
    x = adstocked_spend
    return params.beta_force * (x ** params.alpha_decroissance) / (
        x ** params.alpha_decroissance + k_half_saturation ** params.alpha_decroissance
    )


def simulate_channel_spend(n_days: int, budget_journalier_moyen: float,
                            rng: np.random.Generator, volatilite: float = 0.25) -> np.ndarray:
    """Simulates a plausible daily spend series for one channel: noisy
    around a mean budget (real budgets aren't perfectly flat day to day)."""
    noise = rng.normal(1.0, volatilite, size=n_days).clip(min=0.1)
    return budget_journalier_moyen * noise


def channel_effect(n_days: int, budget_journalier_moyen: float, params: ChannelParams,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Returns (daily_spend, ca_lift_multiplier_contribution) for one channel."""
    spend = simulate_channel_spend(n_days, budget_journalier_moyen, rng)
    adstocked = adstock(spend, params.lambda_saturation)
    k_half_saturation = 2.5 * budget_journalier_moyen  # saturates around ~2.5x typical daily spend
    effect = hill_response(adstocked, params, k_half_saturation)
    return spend, effect
