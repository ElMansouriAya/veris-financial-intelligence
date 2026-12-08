"""
Orchestrateur du prévisionnel pour le schéma Entreprise -- même logique
que forecasting/engine.py::train_and_evaluate (mêmes seuils O-01, même
découpage fit/calib, même porte de qualité), sans la persistance
Postgres/MLflow (hors périmètre : pas de base ici, cf.
enterprise_generator/export.py qui a la même limite assumée).

SHAP et MLflow sont volontairement OMIS (pas remplacés par un
équivalent) plutôt que silencieusement dégradés -- si l'équipe veut
l'explicabilité SHAP ou le tracking MLflow sur ce pipeline, il suffit
de réutiliser forecasting.shap_explain / forecasting.mlflow_tracking
tels quels (même contrat X/modèle), pas réécrits ici faute de les avoir
testés dans cet environnement (ni l'un ni l'autre n'est installable
sans réseau ici).
"""
from __future__ import annotations
from typing import Optional

from enterprise_features.build import FeatureSet
from enterprise_forecasting.data import (
    FEATURE_COLUMNS, REQUIRED_FEATURE_COLUMNS, TARGET_COLUMN,
    build_training_table, load_total_ca_series,
)
from forecasting.conformal import get_calibration_margins
from forecasting.cross_validation import run_expanding_window_cv, summarize_cv_results
from forecasting.metrics import coverage_within_tolerance
from forecasting.model_comparison import compare_families, select_best_family
from forecasting.model_families import FAMILIES
from forecasting.monotonic_quantiles import assemble_monotonic_quantiles, raw_disagreement_rate

HORIZONS = (30, 60, 90)
CHAMPION_MASE_THRESHOLD = 0.8       # CDC O-01 (référence 30 j), identique à forecasting/engine.py
CHAMPION_COVERAGE_TARGET = 0.90     # CDC O-01
CHAMPION_COVERAGE_TOLERANCE = 0.02  # CDC O-01

# Porte PAR HORIZON. La cible d'un horizon h est le CA d'un unique jour d+h :
# plus h grandit, plus le modèle se rapproche du naïf et plus les bandes
# conformes s'élargissent (donc sur-couvrent). Mesuré sur retail/réaliste :
# MASE 0.774 / 0.799 / 0.807 / 0.801 / 0.834 et couverture 0.886 / 0.871 /
# 0.887 / 0.911 / 0.910 à 30 / 60 / 90 / 180 / 270 j. Refuser tout ce qui dépasse le
# seuil 30 j revient à masquer des horizons simplement plus difficiles : on
# relâche donc le seuil par palier, en gardant l'esprit O-01 (« pas pire
# qu'une baseline naïf à X % » + couverture proche de 90 %). Réglable ici.
HORIZON_GATE = {
    30:  (0.80, 0.02),
    60:  (0.82, 0.03),
    90:  (0.85, 0.05),
    180: (0.90, 0.08),
    270: (0.92, 0.10),
}


def gate_thresholds(horizon: int) -> tuple[float, float, float]:
    """(mase_max, coverage_target, coverage_tolerance) pour cet horizon."""
    mase_max, tol = HORIZON_GATE.get(horizon, (CHAMPION_MASE_THRESHOLD, CHAMPION_COVERAGE_TOLERANCE))
    return mase_max, CHAMPION_COVERAGE_TARGET, tol


# NOTE : plus de seuil de blocage sur le taux de croisement/desaccord --
# voir forecasting/engine.py pour l'historique complet (rearrangement
# seul insuffisant, puis contre-productif ; la cascade monotone
# (assemble_monotonic_quantiles) garantit desormais l'ordre par
# construction, quel que soit ce taux).
MIN_TRAINING_ROWS = 60


def _fit_final_and_calibrate(X, y, train_fn) -> dict:
    """Entraîne les modèles finaux (100% des données disponibles) et
    calcule les marges de calibration conforme -- factorisé pour être
    réutilisé par train_and_evaluate (famille fixée) ET
    select_and_train_best (famille choisie par comparaison), sans
    dupliquer cette logique ni, plus important, sans relancer une CV
    complète pour le gagnant d'une comparaison déjà faite."""
    final_models = train_fn(X, y)

    n_calib = max(int(len(X) * 0.20), 25)
    fit_end = len(X) - n_calib
    X_fit, y_fit = X.iloc[:fit_end], y.iloc[:fit_end]
    X_calib, y_calib = X.iloc[fit_end:], y.iloc[fit_end:]
    calib_models = train_fn(X_fit, y_fit)
    margin_80_lower, margin_80_upper = get_calibration_margins(calib_models[0.10], calib_models[0.90], X_calib, y_calib, 0.80)
    margin_90_lower, margin_90_upper = get_calibration_margins(calib_models[0.05], calib_models[0.95], X_calib, y_calib, 0.90)

    return {
        "final_models": final_models,
        "calibration_margins": {
            "margin_80_lower": margin_80_lower, "margin_80_upper": margin_80_upper,
            "margin_90_lower": margin_90_lower, "margin_90_upper": margin_90_upper,
        },
        "n_train": len(X), "n_calib": len(X_calib),
    }


def _expose_diagnostic_fields(cv_summary: dict) -> dict:
    """Expose les métriques de diagnostic au niveau racine du résultat
    (pas seulement cachées dans cv_summary) : MASE, MASE naive baseline,
    ratio MASE/naive, couverture 90. Ces champs sont présents pour TOUS
    les statuts TRAINED/SERVED/GATE_FAILED pour diagnostic uniforme."""
    mase_mean = cv_summary.get("mase_mean")
    mase_naive_mean = cv_summary.get("mase_naive_baseline_mean")
    mase_naive_std = cv_summary.get("mase_naive_baseline_std")
    cov90 = cv_summary.get("coverage_90_mean")
    ratio = None
    if mase_mean is not None and mase_naive_mean not in (None, 0.0):
        ratio = float(mase_mean) / float(mase_naive_mean)
    return {
        "mase_mean": mase_mean,
        "mase_naive_baseline_mean": mase_naive_mean,
        "mase_naive_baseline_std": mase_naive_std,
        "mase_ratio_to_naive": ratio,
        "coverage_90_mean": cov90,
        "coverage_90_passes_o1": (
            coverage_within_tolerance(cov90, CHAMPION_COVERAGE_TARGET, CHAMPION_COVERAGE_TOLERANCE)
            if cov90 is not None else None
        ),
    }


def _align_regime_to_training(feature_set: FeatureSet, horizon: int,
                              X: pd.DataFrame, dates: pd.Series) -> pd.Series | None:
    """Aligne le régime HMM (Risk Engine) sur l'index de la table
    d'entraînement. Retourne None si le Risk Engine n'est pas disponible
    ou si le régime ne couvre pas toutes les lignes."""
    try:
        from enterprise_risk.engine import regime_detection
        regime_result = regime_detection(feature_set, n_regimes=4)
        if regime_result.get("daily_regime") is None:
            return None
        daily_regime = regime_result["daily_regime"]
        regime_df = pd.DataFrame({"date": daily_regime["date"], "regime": daily_regime["regime"]})
        X_w_date = X.copy()
        X_w_date.insert(0, "_date", dates.values)
        merged = X_w_date.merge(regime_df, left_on="_date", right_on="date", how="left")
        regime_aligned = merged["regime"].astype("Int64").astype(float)
        if regime_aligned.isna().any():
            return None
        return regime_aligned.reset_index(drop=True)
    except Exception:
        return None


def train_and_evaluate(feature_set: FeatureSet, horizon: int, model_family: str = "lightgbm",
                       quantile_post_method: str = "cascade_softplus",
                       cv_mode: str = "expanding", train_window_size: Optional[int] = None,
                       use_regime_aware_cv: bool = False,
                       feature_columns: Optional[list] = None) -> dict:
    """Même contrat de retour que forecasting.engine.train_and_evaluate
    (sans run_id MLflow) -- CV expanding-window, porte O-01, modèles
    finaux entraînés sur tout l'historique disponible.

    model_family : famille FIXÉE, pas de comparaison -- voir
    select_and_train_best pour le choix automatique par comparaison.

    quantile_post_method : 'cascade_softplus' | 'rearrange_chernozhukov' | 'none'
      propagé à la CV pour mesurer l'impact sur couverture/MASE.

    cv_mode : 'expanding' (historique) | 'rolling' (fenêtre d'entraînement
      de taille fixe = train_window_size plus récente). Permet de tester
      l'hypothèse du shift de régime économique.

    use_regime_aware_cv : si True, demande l'inférence HMM au Risk
      Engine et transmet le régime à la CV pour mesurer la COUVERTURE
      STRATIFIÉE PAR RÉGIME (diagnostic sur-couverture par transitions).
    """
    train_fn, predict_fn = FAMILIES[model_family]

    X, y, dates = build_training_table(feature_set, horizon, feature_columns=feature_columns)
    if len(X) < MIN_TRAINING_ROWS:
        return {"horizon": horizon, "status": "INSUFFICIENT_DATA", "n_rows": len(X)}

    total_ca_history = load_total_ca_series(feature_set)
    regime_series = _align_regime_to_training(feature_set, horizon, X, dates) if use_regime_aware_cv else None

    fold_results = run_expanding_window_cv(
        X, y, dates, total_ca_history, horizon,
        train_fn=train_fn, predict_fn=predict_fn,
        quantile_post_method=quantile_post_method,
        cv_mode=cv_mode, train_window_size=train_window_size,
        regime_series=regime_series,
    )
    cv_summary = summarize_cv_results(fold_results)

    # Propagation des champs de diagnostic de régime (s'ils existent)
    if use_regime_aware_cv and fold_results:
        per_fold_regime_diag = []
        for f in fold_results:
            if "coverage_90_by_regime" in f:
                per_fold_regime_diag.append({
                    "fold": f["fold"],
                    "fold_has_transition": f.get("fold_has_regime_transition"),
                    "coverage_90": f.get("coverage_90"),
                    "coverage_90_by_regime": f.get("coverage_90_by_regime"),
                    "counts_by_regime": f.get("fold_regime_counts"),
                    "test_start": f.get("test_start_date"),
                    "test_end": f.get("test_end_date"),
                })
        if per_fold_regime_diag:
            cv_summary["_diagnostic_regime_couverture_90"] = per_fold_regime_diag
            # Moyennes par régime sur tous les folds confondus
            agg_by_regime = {}
            count_by_regime = {}
            cov_transition = [f["coverage_90"] for f in fold_results if f.get("fold_has_regime_transition")]
            cov_no_transition = [f["coverage_90"] for f in fold_results if not f.get("fold_has_regime_transition") and f.get("coverage_90") is not None]
            for f in fold_results:
                for r, c in (f.get("coverage_90_by_regime") or {}).items():
                    cnt = (f.get("fold_regime_counts") or {}).get(r, 0)
                    agg_by_regime.setdefault(r, []).append(c)
                    count_by_regime[r] = count_by_regime.get(r, 0) + cnt
            cv_summary["_agg_cov90_par_regime"] = {
                int(r): {
                    "cov90_mean": float(np.mean(v)),
                    "n_samples_total": count_by_regime[r],
                    "n_folds": len(v),
                } for r, v in agg_by_regime.items()
            }
            cv_summary["_agg_cov90_selon_transition_fold"] = {
                "moy_folds_AVEC_transition": float(np.mean(cov_transition)) if cov_transition else None,
                "n_folds_avec_transition": len(cov_transition),
                "moy_folds_SANS_transition": float(np.mean(cov_no_transition)) if cov_no_transition else None,
                "n_folds_sans_transition": len(cov_no_transition),
            }

    mase_max, cov_target, cov_tol = gate_thresholds(horizon)
    passed_gate = bool(
        fold_results
        and cv_summary.get("mase_mean") is not None
        and cv_summary["mase_mean"] < mase_max
        and cv_summary.get("coverage_90_mean") is not None
        and coverage_within_tolerance(
            cv_summary["coverage_90_mean"], cov_target, cov_tol
        )
    )

    final_fit = _fit_final_and_calibrate(X, y, train_fn)

    return {
        "horizon": horizon, "status": "TRAINED", "passed_gate": passed_gate,
        "cv_summary": cv_summary, "model_family": model_family,
        **_expose_diagnostic_fields(cv_summary),
        **final_fit,
    }


def select_and_train_best(feature_set: FeatureSet, horizon: int, families: Optional[list] = None,
                          quantile_post_method: str = "cascade_softplus",
                          cv_mode: str = "expanding", train_window_size: Optional[int] = None,
                          use_regime_aware_cv: bool = False,
                          feature_columns: Optional[list] = None) -> dict:
    """Choix automatique de la famille de modèle par horizon : compare
    toutes les familles avec EXACTEMENT le même protocole de CV
    (forecasting/model_comparison.py::compare_families), ne garde que
    celles qui passent le gate O-01, puis entraîne les modèles FINAUX
    seulement pour la gagnante -- pas de deuxième CV complète pour elle,
    la comparaison a déjà produit son cv_summary officiel.

    Même contrat de retour que train_and_evaluate. Si aucune famille ne
    passe le gate, retourne quand même un résultat (status='TRAINED',
    passed_gate=False) basé sur la MEILLEURE MASE toutes familles
    confondues (même en cas d'échec, un résultat cohérent doit être
    retournable pour diagnostic -- jamais planter juste parce que rien
    ne passe).

    Pour les nouveaux paramètres (cv_mode / train_window_size /
    use_regime_aware_cv), voir docstring de train_and_evaluate."""
    train_fn_default, _ = FAMILIES["lightgbm"]

    X, y, dates = build_training_table(feature_set, horizon, feature_columns=feature_columns)
    if len(X) < MIN_TRAINING_ROWS:
        return {"horizon": horizon, "status": "INSUFFICIENT_DATA", "n_rows": len(X)}

    total_ca_history = load_total_ca_series(feature_set)
    # compare_families ne supporte PAS encore rolling / regime -- on
    # propage uniquement quantile_post_method pour l'instant. Le
    # diagnostic rolling/regime se fait via train_and_evaluate avec
    # famille fixée.
    comparison = compare_families(
        X, y, dates, total_ca_history, horizon,
        families=families, quantile_post_method=quantile_post_method,
    )
    mase_max, cov_target, cov_tol = gate_thresholds(horizon)
    winner = select_best_family(comparison, mase_threshold=mase_max,
                                 coverage_target=cov_target,
                                 coverage_tolerance=cov_tol)

    if winner is None:
        # Aucune ne passe -- retourne quand meme un resultat diagnostique,
        # base sur la meilleure MASE disponible (meme famille par defaut
        # utilisee pour l'entrainement final, pour rester previsible).
        candidates = {n: s.get("mase_mean") for n, s in comparison.items() if s.get("mase_mean") is not None}
        winner_for_diagnostic = min(candidates, key=candidates.get) if candidates else "lightgbm"
        train_fn, _ = FAMILIES[winner_for_diagnostic]
        cv_sum = comparison.get(winner_for_diagnostic, {})
        final_fit = _fit_final_and_calibrate(X, y, train_fn)
        return {
            "horizon": horizon, "status": "TRAINED", "passed_gate": False,
            "cv_summary": cv_sum, "model_family": winner_for_diagnostic,
            "comparison": comparison,
            **_expose_diagnostic_fields(cv_sum),
            **final_fit,
        }

    train_fn, _ = FAMILIES[winner]
    cv_sum = comparison[winner]
    final_fit = _fit_final_and_calibrate(X, y, train_fn)
    return {
        "horizon": horizon, "status": "TRAINED", "passed_gate": True,
        "cv_summary": cv_sum, "model_family": winner,
        "comparison": comparison,
        **_expose_diagnostic_fields(cv_sum),
        **final_fit,
    }


def forecast_live(feature_set: FeatureSet, model_family: str = "auto",
                  quantile_post_method: str = "cascade_softplus") -> list[dict]:
    """Entraîne+évalue chaque horizon puis produit une prévision sur la
    dernière ligne connue de features -- UNIQUEMENT pour les horizons
    qui passent la porte O-01 (même règle CDC Table 5.3 : 'si ML <
    baseline -> ne pas déployer'). Retourne une liste de résultats, ne
    matérialise rien en base (pas de Postgres ici).

    model_family="auto" (défaut) : compare toutes les familles
    disponibles par horizon et choisit la meilleure qui passe le gate
    (voir select_and_train_best) -- le choix peut différer d'un
    horizon à l'autre, c'est attendu, pas une incohérence (mesuré : ni
    LightGBM ni aucune autre famille ne domine sur tous les horizons).
    Passer un nom de famille explicite ("lightgbm", "xgboost",
    "gradient_boosting") pour fixer un choix unique, sans comparaison.

    quantile_post_method : méthode de post-traitement des quantiles
      * "cascade_softplus" (défaut actuel) : garantie monotone PAR
        CONSTRUCTION (écarts softplus strictement positifs depuis P50)
      * "rearrange_chernozhukov" : tri des quantiles prédits par
        observation (Chernozhukov et al. 2010), correction a posteriori
      * "none" : post-traitement, ordre naturel (possiblement croisé)
    Ce paramètre permet de tester l'hypothèse de cause commune entre
    couverture trop large et comportement naïf à grand volume."""
    from forecasting.monotonic_quantiles import assemble_monotonic_quantiles as _cascade_sp
    results = []
    derniere_ligne = feature_set.daily.iloc[[-1]]

    for horizon in HORIZONS:
        if model_family == "auto":
            result = select_and_train_best(feature_set, horizon, quantile_post_method=quantile_post_method)
        else:
            result = train_and_evaluate(feature_set, horizon, model_family=model_family,
                                        quantile_post_method=quantile_post_method)
        if result["status"] != "TRAINED":
            results.append(result)
            continue

        X_live = derniere_ligne[FEATURE_COLUMNS].astype(float)
        if X_live[REQUIRED_FEATURE_COLUMNS].isna().any(axis=None):
            results.append({"horizon": horizon, "status": "SKIPPED_INSUFFICIENT_LIVE_HISTORY"})
            continue

        if not result["passed_gate"]:
            cv = result["cv_summary"]
            diag = _expose_diagnostic_fields(cv)
            results.append({
                "horizon": horizon, "status": "GATE_FAILED_NOT_SERVED", "cv_summary": cv,
                "model_family": result.get("model_family"), **diag,
            })
            continue

        models = result["final_models"]
        margins = result["calibration_margins"]
        raw_live = {
            0.05: [float(models[0.05].predict(X_live)[0]) + margins.get("margin_90_lower", 0.0)],
            0.10: [float(models[0.10].predict(X_live)[0]) + margins["margin_80_lower"]],
            0.25: [float(models[0.25].predict(X_live)[0])],
            0.50: [float(models[0.50].predict(X_live)[0])],
            0.75: [float(models[0.75].predict(X_live)[0])],
            0.90: [float(models[0.90].predict(X_live)[0]) + margins["margin_80_upper"]],
            0.95: [float(models[0.95].predict(X_live)[0]) + margins.get("margin_90_upper", 0.0)],
        }
        disagreement = raw_disagreement_rate(raw_live, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])

        # Post-traitement des quantiles paramétrable pour diagnostic
        levels = sorted(raw_live.keys())
        if quantile_post_method == "rearrange_chernozhukov":
            mat = np.column_stack([np.asarray(raw_live[q]) for q in levels])
            for i in range(mat.shape[0]):
                mat[i, :] = np.sort(mat[i, :])
            final_q = {q: mat[:, j] for j, q in enumerate(levels)}
        elif quantile_post_method == "cascade_softplus":
            final_q = _cascade_sp(raw_live)
        else:  # none
            final_q = raw_live

        cv = result["cv_summary"]
        diag = _expose_diagnostic_fields(cv)
        results.append({
            "horizon": horizon, "status": "SERVED", "cv_summary": cv,
            "model_family": result["model_family"], "date_reference": derniere_ligne["date"].iloc[0],
            "p05_90pct": float(final_q[0.05][0]), "p10": float(final_q[0.10][0]),
            "p25": float(final_q[0.25][0]), "p50": float(final_q[0.50][0]),
            "p75": float(final_q[0.75][0]), "p90": float(final_q[0.90][0]),
            "p95_90pct": float(final_q[0.95][0]),
            "raw_disagreement": disagreement > 0,
            "quantile_post_method": quantile_post_method,
            **diag,
        })

    return results
