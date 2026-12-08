"""
Orchestrateur du Risk Engine pour le schéma Entreprise -- même logique
que risk/engine.py::generate_and_materialize_risk_metrics (même HMM,
même Monte Carlo, même VaR/ES/drawdown), sans la persistance Postgres
(même limite assumée que enterprise_forecasting/engine.py -- pas de
base ici, cohérent avec enterprise_generator/export.py).

Réutilise SANS MODIFICATION risk.regime_hmm / risk.monte_carlo /
risk.var_es / risk.drawdown -- ces modules sont purement calculatoires
(pandas Series/numpy en entrée, résultats en sortie), aucun couplage
Postgres direct -- exactement comme forecasting.conformal /
forecasting.cross_validation ont pu être réutilisés tels quels pour
enterprise_forecasting/. Seul risk/engine.py (l'I/O Postgres) est
remplacé ici, pas la logique de calcul elle-même.

La série de CA source est enterprise_forecasting.data.load_total_ca_series
-- la MÊME cible (cash-basis, net des frictions) que le forecasting
entreprise, pas une source différente ou recalculée séparément. Risk et
Forecasting regardent la même vérité de terrain, comme dans l'ancien
schéma (les deux lisaient clean.fait_ca.ca_net).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from enterprise_features.build import FeatureSet
from enterprise_forecasting.data import load_total_ca_series
from risk.drawdown import drawdown_duration_days, max_drawdown
from risk.monte_carlo import SCENARIOS, cumulative_revenue, simulate_paths
from risk.regime_hmm import N_STATES, STATE_NAMES, current_regime, fit_regime_hmm, label_states_by_mean
from risk.var_es import expected_shortfall, value_at_risk

VAR_ES_HORIZON_DAYS = 30
SCENARIO_HORIZON_DAYS = 90
MIN_HISTORY_DAYS = 60
RISK_SHORTFALL_MIDPOINT = 0.30
RISK_SHORTFALL_SCALE = 0.10


def normalize_revenue_risk(current_revenue: float, baseline_revenue: float) -> tuple[float, float]:
    """Return a smooth risk score and stress probability from recent revenue loss.

    The logistic shortfall signal is measured against a recent baseline, not
    an all-time peak, so recovered revenue does not remain permanently risky.
    """
    baseline = max(float(baseline_revenue), 0.0)
    if baseline == 0.0:
        return 0.18, 0.0

    shortfall = max(0.0, (baseline - float(current_revenue)) / baseline)
    stress_probability = 1.0 / (
        1.0 + np.exp(-(shortfall - RISK_SHORTFALL_MIDPOINT) / RISK_SHORTFALL_SCALE)
    )
    loss_severity = min(shortfall / 0.50, 1.0)
    risk_score = min(1.0, 0.20 + 0.50 * stress_probability + 0.30 * loss_severity)
    return float(risk_score), float(stress_probability)


def compute_risk_metrics(feature_set: FeatureSet, run_date: pd.Timestamp,
                          rng: np.random.Generator | None = None) -> dict:
    """Même contrat de sortie que
    risk.engine.generate_and_materialize_risk_metrics, sans run_id ni
    persistance -- HMM (régime détecté sur fenêtre expanding jusqu'à
    run_date, jamais au-delà) + Monte Carlo (scénario base, 30j) +
    VaR/ES + drawdown historique + les 4 scénarios (90j)."""
    rng = rng or np.random.default_rng()

    full_history = load_total_ca_series(feature_set)
    daily_ca = full_history.loc[:run_date]
    if len(daily_ca) < MIN_HISTORY_DAYS:
        return {"status": "INSUFFICIENT_DATA", "n_days": len(daily_ca)}

    model = fit_regime_hmm(daily_ca)
    label, label_probs = current_regime(model, daily_ca)
    prob_stress = label_probs.get("stress", 0.0)

    ca_last = float(daily_ca.iloc[-1])
    ca_median_30d = float(daily_ca.iloc[-30:].median())
    risk_score, normalized_stress = normalize_revenue_risk(ca_last, ca_median_30d)
    state_order = [label_states_by_mean(model)[i] for i in range(N_STATES)]
    current_state_probs = np.array([label_probs.get(name, 0.0) for name in state_order])

    base_paths = simulate_paths(model, current_state_probs, ca_last, VAR_ES_HORIZON_DAYS, scenario="base", rng=rng)
    monthly_revenue = cumulative_revenue(base_paths)

    var_95 = value_at_risk(monthly_revenue, confidence=0.95)
    var_99 = value_at_risk(monthly_revenue, confidence=0.99)
    es_95 = expected_shortfall(monthly_revenue, confidence=0.95)
    dd_max = max_drawdown(daily_ca)
    dd_duration = drawdown_duration_days(daily_ca)

    scenarios = {}
    for scenario in SCENARIOS:
        paths = simulate_paths(model, current_state_probs, ca_last, SCENARIO_HORIZON_DAYS,
                                scenario=scenario, rng=rng)
        scenarios[scenario] = {
            "p10": np.percentile(paths, 10, axis=0).tolist(),
            "p50": np.percentile(paths, 50, axis=0).tolist(),
            "p90": np.percentile(paths, 90, axis=0).tolist(),
        }

    return {
        "status": "COMPUTED", "run_date": str(run_date.date()),
        "label_regime": label, "probabilite_etat_stress": prob_stress,
        "probabilite_stress_normalisee": normalized_stress,
        "current_ca": ca_last, "ca_median_30d": ca_median_30d,
        "risk_score": risk_score,
        "var_95": var_95, "var_99": var_99, "es_95": es_95,
        "drawdown_max": dd_max, "duree_drawdown": dd_duration,
        "scenarios": scenarios,
    }
