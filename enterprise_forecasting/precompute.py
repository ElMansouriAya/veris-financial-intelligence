"""Prévisions « comme au jour d » (point-in-time) pour le dashboard.

Principe : au lieu d'entraîner un modèle une fois sur tous les jours (ce qui
ferait voir le futur au modèle), on entraîne à intervalles réguliers
(« points de contrôle ») en n'utilisant QUE les données connues ce jour-là,
puis on range les prévisions. Le dashboard n'a plus qu'à lire.

Trois règles, toutes vérifiées par des tests (tests/test_precompute.py) :

1. Un modèle par horizon : dans ce projet la cible d'un horizon h est le CA du
   seul jour d+h (voir enterprise_forecasting.data.build_training_table).
   Un modèle « à 90 jours » ne dit rien du jour +30.
2. Le modèle est choisi par la porte de qualité O-01 (select_and_train_best),
   UNE fois, sur la période initiale. Le seuil est PAR HORIZON (engine.py
   HORIZON_GATE) : la référence 30 j reste MASE < 0.8 et couverture 90 % dans
   [0.88, 0.92], et il se relâche par palier pour les échéances longues,
   intrinsèquement plus difficiles. Un horizon dont aucune famille ne passe sa
   porte n'est PAS servi.
3. Point-in-time : on exclut `encours_a_recevoir_30j`, seule variable dont la
   valeur au jour J dépend de factures émises après J. Mesuré : la retirer ne
   change pas la qualité (MASE 0.762 -> 0.756 à 30 j, 0.759 -> 0.764 à 60 j,
   0.775 -> 0.774 à 90 j sur retail/730 j).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from enterprise_features.build import FeatureSet
from enterprise_forecasting import data as D
from enterprise_forecasting.engine import (
    MIN_TRAINING_ROWS,
    _fit_final_and_calibrate,
    gate_thresholds,
    select_and_train_best,
)
from forecasting.metrics import coverage_within_tolerance
from forecasting.model_families import FAMILIES
from forecasting.monotonic_quantiles import assemble_monotonic_quantiles

DASHBOARD_HORIZONS = (30, 60, 90, 180, 270)
CHECKPOINT_EVERY = 7
SELECTION_DAYS = 1200
MIN_ROWS_FOR_CHECKPOINT = 90          # au moins 90 lignes d'entraînement pour servir un point
EXCLUDED_NON_POINT_IN_TIME = ("encours_a_recevoir_30j",)
QUANTILE_KEYS = ("p05", "p10", "p25", "p50", "p75", "p90", "p95")


def gate_policy(horizon: int) -> Dict[str, float | int]:
    mase_max, coverage_target, coverage_tolerance = gate_thresholds(horizon)
    return {
        "version": 1,
        "mase_max": mase_max,
        "coverage_target": coverage_target,
        "coverage_tolerance": coverage_tolerance,
    }


def revalidate_cached_selection(selection: Dict[str, Any], horizon: int) -> Optional[Dict[str, Any]]:
    """Reapply current O-01 thresholds to stored CV metrics after gate changes.

    Returns None when the old row has no comparisons and must be recomputed.
    """
    if selection.get("override") or selection.get("status") == "INSUFFICIENT_DATA":
        return selection

    policy = gate_policy(horizon)
    if selection.get("gate_policy") == policy:
        return selection

    comparison = selection.get("comparison")
    if not isinstance(comparison, dict) or not comparison:
        return None

    mase_max = policy["mase_max"]
    coverage_target = policy["coverage_target"]
    coverage_tolerance = policy["coverage_tolerance"]
    candidates = []
    passing = []
    for family, metrics in comparison.items():
        mase = metrics.get("mase", metrics.get("mase_mean"))
        coverage = metrics.get("coverage", metrics.get("coverage_90_mean"))
        if mase is None or coverage is None or not np.isfinite(mase) or not np.isfinite(coverage):
            continue
        candidate = (family, float(mase), float(coverage))
        candidates.append(candidate)
        if mase < mase_max and coverage_within_tolerance(coverage, coverage_target, coverage_tolerance):
            passing.append(candidate)

    refreshed = dict(selection)
    refreshed["gate_policy"] = policy
    if passing:
        family, mase, coverage = min(passing, key=lambda item: item[1])
        refreshed.update(status="SERVED", family=family, passed_gate=True, mase=mase, coverage=coverage)
    elif candidates:
        family, mase, coverage = min(candidates, key=lambda item: item[1])
        refreshed.update(status="GATE_FAILED_NOT_SERVED", family=family, passed_gate=False,
                         mase=mase, coverage=coverage)
    else:
        refreshed.update(status="INSUFFICIENT_DATA", family=None, passed_gate=False,
                         mase=None, coverage=None, reason="no_cv_metrics")
    return refreshed


def point_in_time_columns() -> List[str]:
    return [c for c in D.FEATURE_COLUMNS if c not in EXCLUDED_NON_POINT_IN_TIME]


def slice_feature_set(fs: FeatureSet, upto: pd.Timestamp) -> FeatureSet:
    """FeatureSet restreint aux jours <= upto (seule la table journalière est
    utilisée par l'entraînement ; les résumés restent tels quels)."""
    daily = fs.daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily[daily["date"] <= pd.Timestamp(upto)].reset_index(drop=True)
    return FeatureSet(
        daily=daily, catalogue_summary=fs.catalogue_summary, clients_summary=fs.clients_summary,
        geographie=fs.geographie, divergence_momentum_filiale=fs.divergence_momentum_filiale,
        concentration_geographique=fs.concentration_geographique,
    )


def first_usable_row(fs: FeatureSet) -> int:
    """Index (0-based, en jours depuis le début de la table) de la 1re ligne dont
    toutes les variables point-in-time sont renseignées (fenêtres glissantes remplies)."""
    cols = point_in_time_columns()
    ok = fs.daily[cols].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(ok)
    return int(idx[0]) if len(idx) else len(ok)


def min_checkpoint_day(fs: FeatureSet, horizon: int) -> int:
    """Premier jour d (0-based) où l'on dispose d'assez de lignes d'entraînement
    (cible connue : t + h <= d) pour servir un point de contrôle."""
    return first_usable_row(fs) + horizon + MIN_ROWS_FOR_CHECKPOINT - 1


def checkpoint_days(fs: FeatureSet, horizon: int, n_days: int, every: int = CHECKPOINT_EVERY) -> List[int]:
    start = min_checkpoint_day(fs, horizon)
    start = ((start + every - 1) // every) * every     # aligné sur la grille hebdomadaire
    return list(range(start, n_days, every))


def select_family(fs: FeatureSet, as_of: pd.Timestamp, horizon: int) -> Dict[str, Any]:
    """Choisit la famille de modèle qui PASSE la porte O-01 pour cet horizon, en
    n'utilisant que les données <= as_of. Retourne un résumé sérialisable."""
    window = slice_feature_set(fs, as_of)
    res = select_and_train_best(window, horizon, feature_columns=point_in_time_columns())
    if res.get("status") != "TRAINED":
        return {"horizon": horizon, "status": res.get("status", "ERROR"), "family": None, "passed_gate": False,
                "n_rows": res.get("n_rows")}
    cv = res.get("cv_summary") or {}
    comp = {name: {"mase": s.get("mase_mean"), "coverage": s.get("coverage_90_mean")}
            for name, s in (res.get("comparison") or {}).items()}
    if not any(metrics["mase"] is not None and metrics["coverage"] is not None for metrics in comp.values()):
        return {
            "horizon": horizon, "status": "INSUFFICIENT_DATA", "family": None, "passed_gate": False,
            "mase": None, "coverage": None, "selected_on_days_through": str(pd.Timestamp(as_of).date()),
            "comparison": comp, "reason": "no_cv_metrics",
        }
    return {
        "horizon": horizon,
        "status": "SERVED" if res["passed_gate"] else "GATE_FAILED_NOT_SERVED",
        "family": res.get("model_family"), "passed_gate": bool(res["passed_gate"]),
        "mase": cv.get("mase_mean"), "coverage": cv.get("coverage_90_mean"),
        "selected_on_days_through": str(pd.Timestamp(as_of).date()), "comparison": comp,
    }


def train_checkpoint(fs: FeatureSet, as_of: pd.Timestamp, horizon: int, family: str,
                     n_origins: int = 1) -> Optional[Dict[str, Any]]:
    """Entraîne la famille choisie sur les données <= as_of, puis prédit, pour CHAQUE jour d'origine
    de as_of à as_of + n_origins - 1, le CA du jour (origine + horizon).

    Chemin « léger » : modèles finaux + marges de calibration conforme, exactement comme le fait le
    moteur pour ce qu'il sert (forecast_live) -- sans refaire la validation croisée (coûteuse, déjà
    faite pour choisir la famille). Le modèle est figé à as_of ; l'origine t > as_of n'utilise que les
    indicateurs connus au jour t (point-in-time, vérifié par tests), jamais de données postérieures.

    Retour : les champs du jour as_of (p05..p95, compatibles avec l'ancien format) + `origins` : la
    prédiction de chaque jour d'origine couvert par ce point de contrôle.
    """
    cols = point_in_time_columns()
    fs_d = slice_feature_set(fs, as_of)
    X, y, _ = D.build_training_table(fs_d, horizon, feature_columns=cols)
    if len(X) < max(MIN_TRAINING_ROWS, MIN_ROWS_FOR_CHECKPOINT):
        return None

    start = pd.Timestamp(as_of).normalize()
    full = fs.daily.copy()
    full["date"] = pd.to_datetime(full["date"]).dt.normalize()
    rows = full[(full["date"] >= start) & (full["date"] < start + pd.Timedelta(days=max(n_origins, 1)))]
    rows = rows[rows[cols].notna().all(axis=1)]
    if rows.empty or rows["date"].iloc[0] != start:
        return None
    X_rows = rows[cols].astype(float)

    train_fn, _ = FAMILIES[family]
    fit = _fit_final_and_calibrate(X, y, train_fn)
    models, m = fit["final_models"], fit["calibration_margins"]
    raw = {
        0.05: models[0.05].predict(X_rows) + m.get("margin_90_lower", 0.0),
        0.10: models[0.10].predict(X_rows) + m["margin_80_lower"],
        0.25: models[0.25].predict(X_rows),
        0.50: models[0.50].predict(X_rows),
        0.75: models[0.75].predict(X_rows),
        0.90: models[0.90].predict(X_rows) + m["margin_80_upper"],
        0.95: models[0.95].predict(X_rows) + m.get("margin_90_upper", 0.0),
    }
    q = assemble_monotonic_quantiles({lv: [float(v) for v in arr] for lv, arr in raw.items()})
    levels = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    origins = []
    for i, d in enumerate(rows["date"]):
        o = {"date": str(d.date())}
        for key, lv in zip(QUANTILE_KEYS, levels):
            o[key] = max(0.0, float(q[lv][i]))        # un CA quotidien ne peut pas être négatif
        origins.append(o)
    out = {"horizon": horizon, "family": family, "as_of": str(start.date()), "n_train": int(len(X)),
           "target_date": str((start + pd.Timedelta(days=horizon)).date()), "origins": origins}
    for key in QUANTILE_KEYS:
        out[key] = origins[0][key]
    return out
