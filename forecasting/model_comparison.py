from __future__ import annotations
"""
Comparaison de familles de modèles de forecasting -- même protocole de
validation (cross_validation.py::run_expanding_window_cv) pour chacune,
pas une comparaison "à l'aveugle" sur des métriques calculées
différemment. LightGBM n'a jamais été challengé jusqu'ici : c'était un
choix raisonnable par défaut, jamais mis en concurrence -- voir
forecasting/model_families.py pour le pourquoi de ce délai (fiabiliser
d'abord le pipeline de mesure, comparer ensuite).
"""
from typing import Optional

import pandas as pd

from forecasting.cross_validation import run_expanding_window_cv, summarize_cv_results
from forecasting.model_families import FAMILIES


def compare_families(X: pd.DataFrame, y: pd.Series, dates: pd.Series, total_ca_history: pd.Series,
                      horizon: int, families: Optional[list] = None,
                      quantile_post_method: str = "cascade_softplus") -> dict:
    """Retourne {nom_famille: cv_summary} -- une exécution complète de
    validation croisée par famille, mêmes folds, mêmes métriques.

    quantile_post_method propagé à run_expanding_window_cv pour chaque
    famille (comparaison juste : toutes les familles utilisent la même
    méthode de post-traitement)."""
    families = families or list(FAMILIES.keys())
    results = {}
    for name in families:
        train_fn, predict_fn = FAMILIES[name]
        fold_results = run_expanding_window_cv(
            X, y, dates, total_ca_history, horizon,
            train_fn=train_fn, predict_fn=predict_fn,
            quantile_post_method=quantile_post_method,
        )
        results[name] = summarize_cv_results(fold_results)
    return results


def select_best_family(comparison: dict, mase_threshold: float = 0.8,
                        coverage_target: float = 0.90, coverage_tolerance: float = 0.02) -> str | None:
    """Parmi les familles qui passent le gate O-01 (MASE + couverture,
    même seuils que engine.py), retourne celle avec le meilleur MASE.
    None si aucune ne passe -- ne jamais forcer un gagnant parmi des
    perdants."""
    passing = {}
    for name, summary in comparison.items():
        mase_mean = summary.get("mase_mean")
        cov = summary.get("coverage_90_mean")
        if mase_mean is None or cov is None:
            continue
        if mase_mean < mase_threshold and abs(cov - coverage_target) <= coverage_tolerance:
            passing[name] = mase_mean
    if not passing:
        return None
    return min(passing, key=passing.get)
