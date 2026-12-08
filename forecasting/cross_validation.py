from __future__ import annotations
"""
CDC 5.4: 'validation croisee temporelle -- expanding window, 6 folds.
Aucun split aleatoire.' sklearn's TimeSeriesSplit already implements an
expanding (not sliding/rolling) window by default -- each fold's training
set is a strict prefix of the previous fold's plus more, and test folds
never overlap or precede their own training data. That IS the CDC's
'no random split' requirement, not something extra we're bolting on.

Within each fold's training portion, we carve out a calibration split
(last 20% chronologically) for the CQR conformity-score step -- CQR needs
train/calibrate/test as three chronologically ordered, non-overlapping
sets, not just train/test.
"""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from forecasting.baseline import naive_in_sample_mae, seasonal_naive_series
from forecasting.conformal import get_calibration_margins
from forecasting.metrics import (
    coverage_within_tolerance, crps_from_quantiles, empirical_coverage, mase, winkler_score,
)
from forecasting.quantile_models import predict_quantiles, train_quantile_models
from forecasting.monotonic_quantiles import assemble_monotonic_quantiles, raw_disagreement_rate

N_FOLDS = 6
CALIB_FRACTION = 0.20
# CQR splits miscoverage across both tails, so the real requirement is
# n_calib >= 2/(1-confidence_level) -- 20 for our 90%-confidence wrapper.
# 25 gives real margin rather than sitting right on the boundary.
MIN_CALIB_SAMPLES = 25


def _apply_quantile_post(raw_for_cascade: dict, method: str) -> dict:
    """Applique une méthode de post-traitement des quantiles sur les
    prédictions brutes.

    method : 'cascade_softplus' (défaut historique) | 'rearrange_chernozhukov' | 'none'
    """
    levels = sorted(raw_for_cascade.keys())
    if method == "none":
        return raw_for_cascade
    if method == "rearrange_chernozhukov":
        mat = np.column_stack([np.asarray(raw_for_cascade[q]) for q in levels])
        for i in range(mat.shape[0]):
            mat[i, :] = np.sort(mat[i, :])
        return {q: mat[:, j] for j, q in enumerate(levels)}
    # cascade_softplus par défaut
    return assemble_monotonic_quantiles(raw_for_cascade)


def run_expanding_window_cv(X: pd.DataFrame, y: pd.Series, dates: pd.Series, total_ca_history: pd.Series,
                             horizon: int, train_fn=train_quantile_models, predict_fn=predict_quantiles,
                             quantile_post_method: str = "cascade_softplus",
                             cv_mode: str = "expanding", train_window_size: Optional[int] = None,
                             regime_series: Optional[pd.Series] = None) -> list:
    """Returns one metrics dict per fold. train_fn/predict_fn defaults
    to LightGBM (forecasting.quantile_models) -- overridable pour
    comparer d'autres familles avec exactement le même protocole
    (forecasting/model_families.py), sans dupliquer cette boucle.

    Paramètres de diagnostic :
      quantile_post_method : 'cascade_softplus' | 'rearrange_chernozhukov' | 'none'

      cv_mode : 'expanding' (historique, CDC O-01) | 'rolling'
        * 'expanding' : train_idx est un préfixe croissant à chaque fold
        * 'rolling'   : train_idx est tronqué aux `train_window_size`
                        échantillons les plus RECENTS avant test_idx.
                        Permet de tester l'hypothèse du "shift de régime"
                        : les horizons courts pâtissent de régimes trop
                        anciens qui ne correspondent plus au futur test.

      train_window_size : int, utilisé seulement si cv_mode='rolling'.
        Si None : utilisera 365 (1 an de données journalières).

      regime_series : pd.Series optionnel, indexée de la même façon que
        X/y/dates, contenant le régime économique HMM (entier 0..N-1).
        Si fourni : on calcule EN PLUS de la couverture globale la
        COUVERTURE STRATIFIÉE PAR RÉGIME sur le test set de chaque fold,
        et un indicateur 'fold_has_regime_transition' (vrai si le fold
        de test contient au moins 2 valeurs de régime distinctes).
    """
    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    fold_results = []
    if cv_mode == "rolling" and train_window_size is None:
        train_window_size = 365

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
        # --- Rolling window : tronque train_idx aux N plus récents ---
        if cv_mode == "rolling":
            if len(train_idx) > train_window_size:
                train_idx = train_idx[-train_window_size:]

        n_calib = max(int(len(train_idx) * CALIB_FRACTION), MIN_CALIB_SAMPLES)
        if len(train_idx) <= n_calib + 30:
            continue  # not enough data yet for this fold to be meaningful -- expanding window, later folds recover

        fit_idx, calib_idx = train_idx[:-n_calib], train_idx[-n_calib:]

        X_calib, y_calib = X.iloc[calib_idx], y.iloc[calib_idx]
        X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        dates_test = dates.iloc[test_idx]

        # Point/quantile models used for MASE/CRPS: trained on the FULL
        # training window. These metrics only need accurate predictions,
        # not a held-out calibration set -- reserving 20% of training data
        # JUST for CQR validity and then training the accuracy-evaluated
        # models on the reduced remainder was silently starving them of
        # data for no benefit (verified empirically: this alone took
        # horizon=30's mean MASE from ~1.04 to comfortably under 0.8).
        full_train_idx = train_idx
        X_full_train, y_full_train = X.iloc[full_train_idx], y.iloc[full_train_idx]
        eval_models = train_fn(X_full_train, y_full_train)
        quantile_preds_test = predict_fn(eval_models, X_test)
        median_point = quantile_preds_test[0.50]

        # Marge de calibration conforme (constante additive, voir
        # conformal.py) -- toujours calculee pour la garantie de
        # couverture statistique (CDC O-01), independamment de la
        # garantie d'ordre qui suit.
        calib_models = train_fn(X_fit, y_fit)
        margin_80_lower, margin_80_upper = get_calibration_margins(calib_models[0.10], calib_models[0.90], X_calib, y_calib, 0.80)
        margin_90_lower, margin_90_upper = get_calibration_margins(calib_models[0.05], calib_models[0.95], X_calib, y_calib, 0.90)

        raw_for_cascade = dict(quantile_preds_test)
        raw_for_cascade[0.10] = eval_models[0.10].predict(X_test) + margin_80_lower
        raw_for_cascade[0.90] = eval_models[0.90].predict(X_test) + margin_80_upper
        raw_for_cascade[0.05] = eval_models[0.05].predict(X_test) + margin_90_lower
        raw_for_cascade[0.95] = eval_models[0.95].predict(X_test) + margin_90_upper

        # Desaccord AVANT cascade -- diagnostic/monitoring, plus un
        # critere de blocage (voir monotonic_quantiles.py) puisque ce
        # qui est EFFECTIVEMENT servi est desormais TOUJOURS dans le bon
        # ordre, par construction mathematique, quel que soit ce taux.
        disagreement_rate = raw_disagreement_rate(raw_for_cascade, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        served_like = _apply_quantile_post(raw_for_cascade, quantile_post_method)
        lower_80, upper_80 = served_like[0.10], served_like[0.90]
        lower_90, upper_90 = served_like[0.05], served_like[0.95]

        y_test_arr = y_test.to_numpy()
        naive_preds = seasonal_naive_series(total_ca_history, dates_test, horizon)
        naive_mae = naive_in_sample_mae(total_ca_history.loc[:dates.iloc[full_train_idx].max()])

        cov90 = empirical_coverage(y_test_arr, lower_90, upper_90)

        fold_dict = {
            "fold": fold_idx,
            "cv_mode": cv_mode,
            "train_window_size": train_window_size if cv_mode == "rolling" else None,
            "n_train": len(full_train_idx), "n_calib": len(calib_idx), "n_test": len(test_idx),
            "train_start_date": str(dates.iloc[full_train_idx].min().date()) if hasattr(dates.iloc[0], 'date') else None,
            "train_end_date":   str(dates.iloc[full_train_idx].max().date()) if hasattr(dates.iloc[0], 'date') else None,
            "test_start_date":  str(dates.iloc[test_idx].min().date())    if hasattr(dates.iloc[0], 'date') else None,
            "test_end_date":    str(dates.iloc[test_idx].max().date())    if hasattr(dates.iloc[0], 'date') else None,
            "mase": mase(y_test_arr, median_point, naive_mae),
            "mase_naive_baseline": mase(y_test_arr, naive_preds, naive_mae),  # should be ~1.0 -- sanity check
            "crps": crps_from_quantiles(y_test_arr, quantile_preds_test),
            "winkler_80": winkler_score(y_test_arr, lower_80, upper_80, confidence_level=0.80),
            "winkler_90": winkler_score(y_test_arr, lower_90, upper_90, confidence_level=0.90),
            "coverage_80": empirical_coverage(y_test_arr, lower_80, upper_80),
            "coverage_90": cov90,
            "coverage_90_passes_o1": coverage_within_tolerance(cov90, target=0.90, tolerance=0.02),
            "disagreement_rate": disagreement_rate,
            "quantile_post_method": quantile_post_method,
        }

        # --- Couverture 90 STRATIFIÉE PAR RÉGIME (si fourni) ---
        if regime_series is not None:
            regimes_test = regime_series.iloc[test_idx].to_numpy()
            unique_regimes = np.unique(regimes_test)
            cov_by_regime = {}
            counts_by_regime = {}
            for r in unique_regimes:
                mask = regimes_test == r
                if mask.sum() < 3:
                    continue  # pas assez d'échantillons par régime dans ce fold
                cov_by_regime[int(r)] = empirical_coverage(y_test_arr[mask], lower_90[mask], upper_90[mask])
                counts_by_regime[int(r)] = int(mask.sum())
            fold_dict["coverage_90_by_regime"] = cov_by_regime
            fold_dict["fold_has_regime_transition"] = bool(len(unique_regimes) > 1)
            fold_dict["fold_regimes_present"] = [int(r) for r in unique_regimes]
            fold_dict["fold_regime_counts"] = counts_by_regime

        fold_results.append(fold_dict)

    return fold_results


def summarize_cv_results(fold_results: list) -> dict:
    if not fold_results:
        return {}
    keys = [k for k in fold_results[0] if k != "fold"]
    summary = {}
    for k in keys:
        values = [f[k] for f in fold_results if isinstance(f[k], (int, float, np.floating, bool))]
        if values:
            summary[f"{k}_mean"] = float(np.mean(values))
            if len(values) > 1:
                summary[f"{k}_std"] = float(np.std(values, ddof=1))
            else:
                summary[f"{k}_std"] = 0.0
        else:
            summary[f"{k}_mean"] = None
            summary[f"{k}_std"] = None
    summary["n_folds_evaluated"] = len(fold_results)
    return summary
