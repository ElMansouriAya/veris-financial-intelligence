"""Tests de non-régression de enterprise_ui/sim_bridge.py (couche de données du dashboard).

Chaque test correspond à un bug réellement rencontré :
  * risk_score saturé à 1.0 sur les profils peu denses (SaaS/Industrie)
  * série de CA tronquée qui perd les derniers jours sans paiement
  * lenteur O(n²) du risk trend
  * Monte Carlo HMM qui produisait +300 % / -74 %
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_ui import sim_bridge
from enterprise_ui.sim_bridge import (
    ca_series_until,
    compute_forecast_path,
    compute_risk_metrics,
    compute_risk_trend,
    compute_stress_scenarios,
    dashboard_snapshot,
    memory_tick,
)
from simulation.stream_simulator import StreamSimulator

DAYS = 150


def _sim(company: str, days: int = DAYS) -> StreamSimulator:
    ds = generate(EnterpriseProfile(type_entreprise=company, seed=42, horizon_simulation_jours=days))
    return StreamSimulator(dataset_complet=ds, engine_postgres=None)


@pytest.fixture(scope="module")
def retail_sim() -> StreamSimulator:
    return _sim("retail")


@pytest.fixture(scope="module")
def saas_sim() -> StreamSimulator:
    return _sim("saas")


def test_ca_series_is_calendar_aligned_and_complete(saas_sim):
    """Un jour sans paiement vaut 0 € et la série couvre TOUS les jours jusqu'à d
    (l'ancienne série tronquée perdait les derniers jours sans activité)."""
    for d in (40, 90, 149):
        s = ca_series_until(saas_sim, d)
        assert len(s) == d + 1
        assert (s >= 0).all()


def test_fast_series_matches_truncated_dataset_where_defined(retail_sim):
    """Le chemin rapide donne exactement les mêmes valeurs que la reconstruction
    sur dataset tronqué (aucune fuite du futur, aucune divergence)."""
    d = 100
    fast = ca_series_until(retail_sim, d)
    _, _, truncated = sim_bridge.build_features(d, retail_sim)
    truncated = truncated.astype(float)
    truncated.index = pd.DatetimeIndex(truncated.index).normalize()
    common = fast.index.intersection(truncated.index)
    assert len(common) > 0.9 * len(truncated)
    np.testing.assert_allclose(fast.loc[common].to_numpy(), truncated.loc[common].to_numpy(), atol=1e-6)


@pytest.mark.parametrize("company", ["saas", "industrie", "retail"])
def test_risk_score_is_not_saturated(company):
    """Régression : sur un profil intermittent, un seul jour à 0 € ne doit plus
    saturer le score à 1.0 (avant correctif : jusqu'à 29 % des jours > 0.95)."""
    sim = _sim(company, 200)
    ca = ca_series_until(sim, 199).tolist()
    scores = np.array([compute_risk_metrics(ca[: i + 1])["risk_score"] for i in range(40, len(ca))])
    assert (scores > 0.95).mean() < 0.08, f"{company}: score saturé {(scores > 0.95).mean():.0%} du temps"
    assert 0.0 <= scores.min() and scores.max() <= 1.0


def test_risk_trend_cache_is_incremental_and_identical(retail_sim):
    ca = ca_series_until(retail_sim, 120)
    full_dates, full_scores = compute_risk_trend(ca)                 # sans cache
    sim_bridge._RISK_TREND_CACHE.pop(retail_sim, None)
    for end in (60, 90, 121):                                         # avec cache, par étapes
        d, s = compute_risk_trend(ca.iloc[:end], sim=retail_sim)
    assert d == full_dates and s == pytest.approx(full_scores)


def test_identity_cache_rejects_a_stale_entry_for_a_reused_id():
    import weakref

    class Simulator:
        pass

    stale_sim, current_sim = Simulator(), Simulator()
    cache = sim_bridge._IdentityCache()
    cache._entries[id(current_sim)] = (weakref.ref(stale_sim), "wrong profile")

    assert cache.get(current_sim) is None
    cache[current_sim] = "current profile"
    assert cache.get(current_sim) == "current profile"


def test_stress_scenarios_are_bounded_and_ordered(retail_sim):
    ca = ca_series_until(retail_sim, 149)
    sc = compute_stress_scenarios(ca)
    assert sc is not None
    assert sc["base"] == pytest.approx(0.0)
    assert sc["choc"] <= sc["stress"] <= 0.0 <= sc["optimiste"]       # ordre logique des scénarios
    assert all(-1.0 <= v <= 3.0 for v in sc.values())                  # plus jamais de +300 % / -74 %
    assert compute_stress_scenarios(ca) == sc                          # déterministe


def test_stress_scenarios_need_history():
    assert compute_stress_scenarios(pd.Series([100.0] * 20)) is None


def test_snapshot_before_start_has_every_key_the_ui_reads(retail_sim):
    snap = dashboard_snapshot(retail_sim, -1, None)
    for key in ("risk_score", "prob_stress", "deltas", "cum_p50", "stress_series", "monte_carlo_deltas",
                "heuristic_mase", "orders_count", "clients_count", "var_95", "es_95", "max_drawdown", "regime_label"):
        assert key in snap, key


def test_snapshot_values_are_coherent(retail_sim):
    jour = -1
    for _ in range(121):
        jour, tick = memory_tick(retail_sim, jour)
    snap = dashboard_snapshot(retail_sim, jour, tick, horizon_forecast=60)
    assert snap["day_index"] == 120
    assert len(snap["cum_p50"]) == 60 and snap["cum_p05"][-1] <= snap["cum_p50"][-1] <= snap["cum_p95"][-1]
    assert all(a <= b + 1e-9 for a, b in zip(snap["cum_p50"], snap["cum_p50"][1:]))      # cumul croissant
    assert snap["var_95"] is None or snap["var_95"] >= 0
    assert snap["es_95"] is None or snap["var_95"] is None or snap["es_95"] >= snap["var_95"] - 1e-9
    assert snap["orders_count"] >= snap["clients_count"] > 0
    assert 0.0 <= snap["risk_score"] <= 1.0 and 0.0 <= snap["prob_stress"] <= 1.0
    assert len(snap["stress_series"]) == len(snap["risk_scores"])


def test_fallback_forecast_reuses_observed_weekly_revenue_pattern():
    weekly_offsets = [0, 180, -90, 120, -45, 220, -130]
    history = [1200.0 + 1.5 * i + weekly_offsets[i % 7] for i in range(84)]
    forecast = compute_forecast_path(history, pd.Timestamp("2023-03-25"), horizon=28)

    first_week = forecast["p50"][:7]
    assert len({round(value, 1) for value in first_week}) >= 5
    assert len(forecast["p50"]) == len(forecast["p05"]) == 28
    assert all(lo <= med <= hi for lo, med, hi in zip(forecast["p05"], forecast["p50"], forecast["p95"]))
