"""Courbe de prévision construite à partir des prédictions RÉELLES du modèle, une par jour.

Le modèle d'horizon h fait, chaque jour o, une prédiction pour le jour o + h. Mises côte à côte,
ces prédictions donnent une valeur pour chaque jour :
  * passé  : la prédiction faite h jours plus tôt pour chaque jour -> comparable au CA réellement observé ;
  * futur  : les h prochains jours (aujourd'hui + 1 ... aujourd'hui + h) correspondent aux origines
             d'aujourd'hui - h + 1 ... aujourd'hui, toutes déjà connues. Chaque jour futur a donc
             sa propre valeur (prédite avec h jours d'avance), sans aucune interpolation.

Seule la vue CUMULÉE contient une hypothèse : la bande de la somme des jours (bruit quotidien
indépendant + erreur de niveau persistante). La vue quotidienne n'ajoute rien au modèle.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

_Z = {"p05": -1.645, "p25": -0.675, "p50": 0.0, "p75": 0.675, "p95": 1.645}
_KEYS = ("p05", "p25", "p50", "p75", "p95")
PAST_DAYS = 90


def daily_noise(ca_history: Sequence[float]) -> float:
    """Bruit propre à chaque jour : écart-type de (CA - moyenne mobile 7 j centrée), sur 120 jours."""
    hist = np.asarray(ca_history[-120:], dtype=float)
    if len(hist) < 14:
        return 0.0
    smooth = np.convolve(hist, np.ones(7) / 7, mode="valid")
    resid = hist[3:3 + len(smooth)] - smooth
    return float(np.std(resid)) if len(resid) > 1 else 0.0


def build_model_fan(store: Any, day: int, horizon: int, ca_history: Sequence[float]) -> Optional[Dict[str, Any]]:
    """Courbe réelle pour `horizon`, vue depuis le jour `day` (0-based).

    None  : le modèle de cet horizon n'est pas servi (porte non passée) ou n'a encore rien prédit.
    {"partial": True, ...} : prédit, mais pas encore sur toute la fenêtre des `horizon` prochains jours.
    {"partial": False, ...} : courbe complète (prédictions de chaque jour, passé et futur).
    """
    if store is None or day < 0 or not store.is_served(horizon):
        return None
    pred = store.rolling(horizon, day)                       # {jour cible: quantiles}, origines <= day
    if not pred:
        return None

    future = list(range(day + 1, day + horizon + 1))
    missing = [t for t in future if t not in pred]
    origin_min = min(pred) - horizon                          # première origine qui a une prédiction
    if missing:
        return {"partial": True, "covered": horizon - len(missing), "horizon": horizon,
                "first_full_day": origin_min + horizon - 1}

    daily = {q: [pred[t][q] for t in future] for q in _KEYS}

    past_targets = [t for t in range(max(0, day - PAST_DAYS + 1), day + 1) if t in pred]
    past = {"x": [t - day for t in past_targets],
            "daily": {q: [pred[t][q] for t in past_targets] for q in _KEYS},
            "actual": [float(ca_history[t]) for t in past_targets]}

    # Bande cumulée (hypothèse) : bruit quotidien indépendant + erreur de niveau persistante.
    sigma_noise = daily_noise(ca_history)
    sigma_tot = (np.asarray(daily["p95"]) - np.asarray(daily["p05"])) / (2 * 1.645)
    sigma_level = np.sqrt(np.maximum(sigma_tot ** 2 - sigma_noise ** 2, 0.0))
    n = np.arange(1, horizon + 1)
    sigma_cum = np.sqrt(n * sigma_noise ** 2 + np.cumsum(sigma_level) ** 2)
    cum50 = np.cumsum(daily["p50"])
    cum = {q: np.clip(cum50 + _Z[q] * sigma_cum, 0.0, None).tolist() for q in _KEYS}

    latest = store.latest(horizon, day) or {}
    return {
        "partial": False, "horizon": horizon, "x": list(range(1, horizon + 1)),
        "daily": daily, "cum": cum, "past": past,
        "family": (store._selection.get(horizon) or {}).get("family"),
        "as_of_day": int(latest.get("day_index", day)),
        "sigma_noise": sigma_noise,
        "sigma_cum": {"independent": np.sqrt(np.cumsum(sigma_tot ** 2)).tolist(),
                      "correlated": np.cumsum(sigma_tot).tolist(), "used": sigma_cum.tolist()},
    }
