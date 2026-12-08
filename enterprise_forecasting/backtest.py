"""
Prédictions "walk-forward" sur TOUTE la période disponible, pas
seulement un point ponctuel à J+horizon depuis aujourd'hui
(contrairement à enterprise_forecasting.engine.forecast_live, qui ne
donne que 3 points : J+30/60/90 depuis la toute dernière date connue).

Répond à un besoin précis : voir, jour par jour sur toute la période
testable, ce que le modèle AURAIT prédit à horizon fixe, comparé à ce
qui s'est RÉELLEMENT passé -- pour juger visuellement si le modèle
prédit bien ou mal, pas seulement lire un score MASE agrégé.

Réutilise EXACTEMENT la même mécanique que
forecasting.cross_validation.run_expanding_window_cv (mêmes constantes
N_FOLDS/CALIB_FRACTION/MIN_CALIB_SAMPLES, même découpage
train/calib/test, mêmes modèles) -- la seule différence est que cette
fonction CAPTURE et RETOURNE les prédictions point par point de chaque
fold plutôt que seulement leurs métriques agrégées (ce que
run_expanding_window_cv fait déjà en interne, mais ne renvoie pas,
cf. forecasting/cross_validation.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from forecasting.conformal import get_calibration_margins
from forecasting.cross_validation import N_FOLDS, CALIB_FRACTION, MIN_CALIB_SAMPLES
from forecasting.monotonic_quantiles import assemble_monotonic_quantiles, raw_disagreement_rate
from forecasting.quantile_models import train_quantile_models

from enterprise_features.build import FeatureSet
from enterprise_forecasting.data import build_training_table, load_total_ca_series


def walk_forward_predictions(feature_set: FeatureSet, horizon: int) -> pd.DataFrame:
    """Retourne une ligne PAR JOUR testable (pas par fold), avec :
    - date            : jour où la prévision est faite
    - target_date     : date + horizon (jour prédit)
    - y_reel          : CA net réellement observé à target_date
    - p10/p50/p90     : prévision (intervalle 80%)
    - p05/p95         : prévision (intervalle 90%)
    - erreur_pct      : (p50 - y_reel) / y_reel -- pour juger la qualité visuellement
    - fold            : numéro du fold expanding-window (traçabilité)

    Les tout premiers jours de l'historique n'apparaissent jamais (il
    faut d'abord un premier fold de taille suffisante pour entraîner un
    modèle, comme pour toute validation croisée expanding-window) --
    résultat attendu, pas un bug : voir couverture_periode() pour juger
    si c'est suffisant sur ton horizon de simulation.
    """
    X, y, dates = build_training_table(feature_set, horizon)

    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
        n_calib = max(int(len(train_idx) * CALIB_FRACTION), MIN_CALIB_SAMPLES)
        if len(train_idx) <= n_calib + 30:
            continue  # même garde-fou que run_expanding_window_cv

        fit_idx, calib_idx = train_idx[:-n_calib], train_idx[-n_calib:]
        X_calib, y_calib = X.iloc[calib_idx], y.iloc[calib_idx]
        X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        dates_test = dates.iloc[test_idx]

        eval_models = train_quantile_models(X.iloc[train_idx], y.iloc[train_idx])
        median_point = eval_models[0.50].predict(X_test)

        calib_models = train_quantile_models(X_fit, y_fit)
        margin_80_lower, margin_80_upper = get_calibration_margins(calib_models[0.10], calib_models[0.90], X_calib, y_calib, 0.80)
        margin_90_lower, margin_90_upper = get_calibration_margins(calib_models[0.05], calib_models[0.95], X_calib, y_calib, 0.90)

        # Cascade monotone garantie PAR CONSTRUCTION (monotonic_quantiles.py),
        # meme mecanisme que engine.py : p10/p90/p05/p95 = eval_models
        # (memes donnees que p50, PLUS la marge de calibration conforme
        # additive) puis assemblage en cascade depuis P50 -- plus le
        # rearrangement par tri (retire, s'est revele contre-productif
        # dans ce meme projet, voir forecasting/engine.py). Vectorise sur
        # tout le fold de test, pas ligne par ligne.
        raw_for_cascade = {
            0.05: eval_models[0.05].predict(X_test) + margin_90_lower,
            0.10: eval_models[0.10].predict(X_test) + margin_80_lower,
            0.25: eval_models[0.25].predict(X_test),
            0.50: median_point,
            0.75: eval_models[0.75].predict(X_test),
            0.90: eval_models[0.90].predict(X_test) + margin_80_upper,
            0.95: eval_models[0.95].predict(X_test) + margin_90_upper,
        }
        disagreement_rate = raw_disagreement_rate(raw_for_cascade, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        cascaded = assemble_monotonic_quantiles(raw_for_cascade)

        y_test_arr = y_test.to_numpy()
        for i in range(len(test_idx)):
            rows.append({
                "date": dates_test.iloc[i],
                "target_date": dates_test.iloc[i] + pd.Timedelta(days=horizon),
                "y_reel": y_test_arr[i],
                "p05": cascaded[0.05][i], "p10": cascaded[0.10][i], "p50": cascaded[0.50][i],
                "p90": cascaded[0.90][i], "p95": cascaded[0.95][i],
                "fold": fold_idx,
                "etait_desordonne": bool(np.any([
                    raw_for_cascade[0.05][i] > raw_for_cascade[0.10][i],
                    raw_for_cascade[0.10][i] > raw_for_cascade[0.25][i],
                    raw_for_cascade[0.25][i] > raw_for_cascade[0.50][i],
                    raw_for_cascade[0.50][i] > raw_for_cascade[0.75][i],
                    raw_for_cascade[0.75][i] > raw_for_cascade[0.90][i],
                    raw_for_cascade[0.90][i] > raw_for_cascade[0.95][i],
                ])),
            })

    result = pd.DataFrame(rows).sort_values("target_date").reset_index(drop=True)
    if len(result):
        result["erreur_pct"] = (result["p50"] - result["y_reel"]) / result["y_reel"].replace(0, np.nan)
    return result


def couverture_periode(feature_set: FeatureSet, walk_forward: pd.DataFrame) -> dict:
    """Combien de la période totale simulée est effectivement couverte
    par des prédictions walk-forward -- pour juger si c'est assez avant
    de tirer des conclusions visuelles."""
    total_jours = len(feature_set.daily)
    jours_predits = walk_forward["target_date"].nunique() if len(walk_forward) else 0
    return {
        "jours_total_simules": total_jours,
        "jours_avec_prediction": jours_predits,
        "part_couverte": jours_predits / total_jours if total_jours else 0.0,
    }
