from __future__ import annotations

import time
import uuid
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.model_forecast import router as model_forecast_router
from api.schemas import (
    EnterpriseProfileRequest,
    FeaturesRequest,
    FeaturesResponse,
    ForecastHorizonResult,
    ForecastRequest,
    ForecastResponse,
    GenerateRequest,
    GenerateResponse,
    GenerateRowCounts,
    PipelineRunAllRequest,
    PipelineRunAllResponse,
    RiskRequest,
    RiskResponse,
)

# ── Imports des 4 briques du pipeline VERIS ────────────────────────────────
from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import EnterpriseDataset, generate
from enterprise_features.base import FeatureInputs
from enterprise_features.build import FeatureSet, build_all
from enterprise_forecasting.engine import (
    FEATURE_COLUMNS,
    forecast_live,
    select_and_train_best,
    train_and_evaluate,
)
from enterprise_risk.engine import MIN_HISTORY_DAYS, compute_risk_metrics


# ── Helpers : sérialisation JSON-safe ──────────────────────────────────────

def _jsonable(obj: Any) -> Any:
    """Convertit récursivement numpy/pandas/TimeDelta en types natifs JSON-sérialisables.
    Utilisé pour nettoyer les dict de sortie des briques (catalogue_summary,
    concentration_geographique…) avant de les passer à Pydantic."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, (pd.DataFrame,)):
        return {k: _jsonable(v) for k, v in obj.to_dict(orient="index").items()}
    if isinstance(obj, (pd.Series,)):
        return {str(k): _jsonable(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(x) for x in obj]
    try:
        return float(obj)
    except Exception:
        return str(obj)


# ── Application FastAPI ────────────────────────────────────────────────────

app = FastAPI(
    title="VERIS — Enterprise Risk & Forecasting Platform API",
    description=(
        "API REST exposant les 4 briques du pipeline VERIS :\n"
        "- Génération de données financières synthétiques\n"
        "- Extraction de features/KPIs\n"
        "- Prévisions financières (Forecasting)\n"
        "- Évaluation des risques (Risk Engine)\n"
        "\nLes endpoints /api/v1/generate|features|forecast|risk|pipeline acceptent un profil d'entreprise et "
        "réexécutent les étapes préalables à chaque appel (HTTP sans état : plusieurs minutes pour les prévisions).\n"
        "\nPour des prévisions RAPIDES, utiliser /api/v1/model-forecast/* : lecture seule du cache précalculé "
        "(le même que le dashboard et le chat), réponse en quelques millisecondes."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.include_router(model_forecast_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers : conversion requête Pydantic → dataclasses du pipeline ───────

def _to_enterprise_profile(req: EnterpriseProfileRequest) -> EnterpriseProfile:
    """Convertit un Pydantic request en l'EnterpriseProfile dataclass
    attendue par enterprise_generator.engine.generate()."""
    return EnterpriseProfile(
        type_entreprise=req.type_entreprise,
        scenario=req.scenario,
        horizon_simulation_jours=req.horizon_simulation_jours,
        nb_produits=req.nb_produits,
        nb_services=req.nb_services,
        nb_canaux=req.nb_canaux,
        nb_filiales=req.nb_filiales,
        ca_mensuel_base=req.ca_mensuel_base,
        seed=req.seed,
        budget_marketing_pct_ca=req.budget_marketing_pct_ca,
        pays_disponibles=list(req.pays_disponibles),
        concentration_geo_cible=req.concentration_geo_cible,
        part_lignes_produit=req.part_lignes_produit,
        segment_taux_acquisition_jour=req.segment_taux_acquisition_jour,
        segment_taux_churn_mensuel=req.segment_taux_churn_mensuel,
        segment_valeur_moyenne_commande=req.segment_valeur_moyenne_commande,
        incident_livraison_applicable=req.incident_livraison_applicable,
    )


def _run_generate(req: GenerateRequest) -> tuple[EnterpriseDataset, GenerateResponse]:
    """Exécute la brique #1 (génération) et retourne (dataset, réponse HTTP)."""
    profile = _to_enterprise_profile(req)
    dataset: EnterpriseDataset = generate(profile)

    dates_gt = dataset.ground_truth.get("dates")
    premiere = str(pd.Timestamp(dates_gt[0]).date()) if dates_gt is not None else "N/A"
    derniere = str(pd.Timestamp(dates_gt[-1]).date()) if dates_gt is not None else "N/A"

    row_counts = GenerateRowCounts(
        entreprise=len(dataset.entreprise),
        filiales=len(dataset.filiales),
        produits=len(dataset.produits),
        services=len(dataset.services),
        canaux=len(dataset.canaux),
        campagnes=len(dataset.campagnes),
        marketing=len(dataset.marketing),
        clients=len(dataset.clients),
        commandes=len(dataset.commandes),
        lignes_commande=len(dataset.lignes_commande),
        factures=len(dataset.factures),
        paiements=len(dataset.paiements),
        incidents_livraison=len(dataset.incidents_livraison),
        sav=len(dataset.sav),
        retours=len(dataset.retours),
        avoirs=len(dataset.avoirs),
    )

    resp = GenerateResponse(
        status="GENERATED",
        type_entreprise=req.type_entreprise,
        scenario=req.scenario,
        seed=req.seed,
        horizon_jours=req.horizon_simulation_jours,
        premiere_date=premiere,
        derniere_date=derniere,
        row_counts=row_counts,
    )
    return dataset, resp


def _run_features(req: FeaturesRequest, dataset: Optional[EnterpriseDataset] = None) -> tuple[FeatureSet, FeaturesResponse]:
    """Exécute la brique #2 (features). Réutilise le dataset si fourni, sinon le génère."""
    if dataset is None:
        dataset, _ = _run_generate(req)
    inputs: FeatureInputs = FeatureInputs.from_dataset(dataset)
    feature_set: FeatureSet = build_all(inputs)

    daily = feature_set.daily
    resp = FeaturesResponse(
        status="COMPUTED",
        type_entreprise=req.type_entreprise,
        scenario=req.scenario,
        n_jours_couverture=len(daily),
        daily_features_lignes=daily.shape[0],
        daily_features_colonnes=daily.shape[1],
        daily_feature_columns=[c for c in daily.columns],
        catalogue_summary=_jsonable(feature_set.catalogue_summary),
        clients_summary=_jsonable(feature_set.clients_summary),
        concentration_geographique=_jsonable(feature_set.concentration_geographique),
    )
    return feature_set, resp


def _run_forecast(req: ForecastRequest, feature_set: Optional[FeatureSet] = None) -> ForecastResponse:
    """Exécute la brique #3 (forecasting). Construit FeatureSet si non fourni."""
    if feature_set is None:
        feature_set, _ = _run_features(req)

    horizon_results: list[ForecastHorizonResult] = []

    for horizon in req.horizons:
        if req.model_family == "auto":
            result = select_and_train_best(
                feature_set, horizon,
                quantile_post_method=req.quantile_post_method,
            )
        else:
            result = train_and_evaluate(
                feature_set, horizon,
                model_family=req.model_family,
                quantile_post_method=req.quantile_post_method,
            )

        # Status final : si SERVED ou GATE_FAILED (cas où forecast_live fait le gate)
        # on refait la prédiction live pour avoir les quantiles finaux.
        status = result.get("status", "TRAINED")
        if status != "TRAINED":
            horizon_results.append(ForecastHorizonResult(
                horizon=horizon,
                status=status,  # INSUFFICIENT_DATA
                n_rows=result.get("n_rows"),
            ))
            continue

        # Génération de la prédiction LIVE sur la dernière ligne connue
        try:
            from enterprise_forecasting.data import FEATURE_COLUMNS, REQUIRED_FEATURE_COLUMNS
            from forecasting.monotonic_quantiles import assemble_monotonic_quantiles, raw_disagreement_rate

            derniere_ligne = feature_set.daily.iloc[[-1]]
            passed_gate = bool(result.get("passed_gate", False))
            diag_fields = {k: result.get(k) for k in [
                "mase_mean", "mase_ratio_to_naive", "coverage_90_mean",
            ]}

            if not passed_gate:
                horizon_results.append(ForecastHorizonResult(
                    horizon=horizon,
                    status="GATE_FAILED_NOT_SERVED",
                    model_family=result.get("model_family"),
                    passed_gate=False,
                    **diag_fields,
                ))
                continue

            X_live = derniere_ligne[FEATURE_COLUMNS].astype(float)
            if X_live[REQUIRED_FEATURE_COLUMNS].isna().any(axis=None):
                horizon_results.append(ForecastHorizonResult(
                    horizon=horizon,
                    status="SKIPPED_INSUFFICIENT_LIVE_HISTORY",
                    model_family=result.get("model_family"),
                    passed_gate=True,
                    **diag_fields,
                ))
                continue

            models = result["final_models"]
            margins = result.get("calibration_margins", {})
            raw_live = {
                0.05: [float(models[0.05].predict(X_live)[0]) + margins.get("margin_90_lower", 0.0)],
                0.10: [float(models[0.10].predict(X_live)[0]) + margins.get("margin_80_lower", 0.0)],
                0.25: [float(models[0.25].predict(X_live)[0])],
                0.50: [float(models[0.50].predict(X_live)[0])],
                0.75: [float(models[0.75].predict(X_live)[0])],
                0.90: [float(models[0.90].predict(X_live)[0]) + margins.get("margin_80_upper", 0.0)],
                0.95: [float(models[0.95].predict(X_live)[0]) + margins.get("margin_90_upper", 0.0)],
            }
            levels = sorted(raw_live.keys())
            if req.quantile_post_method == "rearrange_chernozhukov":
                mat = np.column_stack([np.asarray(raw_live[q]) for q in levels])
                for i in range(mat.shape[0]):
                    mat[i, :] = np.sort(mat[i, :])
                final_q = {q: mat[:, j] for j, q in enumerate(levels)}
            elif req.quantile_post_method == "cascade_softplus":
                final_q = assemble_monotonic_quantiles(raw_live)
            else:
                final_q = raw_live

            disagreement = raw_disagreement_rate(raw_live, levels) > 0

            horizon_results.append(ForecastHorizonResult(
                horizon=horizon,
                status="SERVED",
                model_family=result.get("model_family"),
                date_reference=str(pd.Timestamp(derniere_ligne["date"].iloc[0]).date()),
                p05_90pct=float(final_q[0.05][0]),
                p10=float(final_q[0.10][0]),
                p25=float(final_q[0.25][0]),
                p50=float(final_q[0.50][0]),
                p75=float(final_q[0.75][0]),
                p90=float(final_q[0.90][0]),
                p95_90pct=float(final_q[0.95][0]),
                passed_gate=True,
                raw_disagreement=disagreement,
                **diag_fields,
            ))
        except Exception as exc:  # fallback — ne jamais casser l'endpoint sur une erreur de live
            diag_fields = {k: result.get(k) for k in [
                "mase_mean", "mase_ratio_to_naive", "coverage_90_mean",
            ]}
            horizon_results.append(ForecastHorizonResult(
                horizon=horizon,
                status="TRAINED",
                model_family=result.get("model_family"),
                passed_gate=bool(result.get("passed_gate", False)),
                note=f"Live prediction skipped: {type(exc).__name__}",
                **diag_fields,
            ))

    return ForecastResponse(
        status="DONE",
        type_entreprise=req.type_entreprise,
        scenario=req.scenario,
        model_family_strategy=req.model_family,
        quantile_post_method=req.quantile_post_method,
        horizons=list(req.horizons),
        results=horizon_results,
    )


def _run_risk(req: RiskRequest, feature_set: Optional[FeatureSet] = None) -> RiskResponse:
    """Exécute la brique #4 (risque). Construit FeatureSet si non fourni."""
    if feature_set is None:
        feature_set, _ = _run_features(req)

    full_history_dates = feature_set.daily["date"]
    offset = min(req.run_date_offset_from_end, max(0, len(full_history_dates) - MIN_HISTORY_DAYS))
    idx = len(full_history_dates) - 1 - offset
    if idx < MIN_HISTORY_DAYS - 1:
        idx = len(full_history_dates) - 1
    run_date = pd.Timestamp(full_history_dates.iloc[idx])

    rng = np.random.default_rng(req.seed)
    metrics = compute_risk_metrics(feature_set, run_date, rng=rng)

    if metrics.get("status") == "INSUFFICIENT_DATA":
        return RiskResponse(
            status="INSUFFICIENT_DATA",
            type_entreprise=req.type_entreprise,
            scenario=req.scenario,
            n_days_history=metrics.get("n_days"),
        )

    return RiskResponse(
        status="COMPUTED",
        type_entreprise=req.type_entreprise,
        scenario=req.scenario,
        run_date=metrics.get("run_date"),
        n_days_history=len(full_history_dates),
        label_regime=metrics.get("label_regime"),
        probabilite_etat_stress=metrics.get("probabilite_etat_stress"),
        var_95=metrics.get("var_95"),
        var_99=metrics.get("var_99"),
        es_95=metrics.get("es_95"),
        drawdown_max=metrics.get("drawdown_max"),
        duree_drawdown=metrics.get("duree_drawdown"),
        scenarios=metrics.get("scenarios"),
    )


# ── Routes : endpoints publics ──────────────────────────────────────────────

@app.get("/", tags=["meta"], summary="Root / Health check")
def root():
    return {
        "name": "VERIS Enterprise Risk & Forecasting API",
        "version": app.version,
        "status": "running",
        "docs_swagger": "/docs",
        "docs_redoc": "/redoc",
        "endpoints": {
            "generate": "POST /api/v1/generate",
            "features": "POST /api/v1/features",
            "forecast": "POST /api/v1/forecast",
            "risk": "POST /api/v1/risk",
            "pipeline_run_all": "POST /api/v1/pipeline/run-all",
        },
    }


@app.get("/health", tags=["meta"], summary="Health check minimal")
def health():
    return {"status": "ok"}


# ──────────────────────────── 1. POST /api/v1/generate ─────────────────────

@app.post(
    "/api/v1/generate",
    tags=["pipeline"],
    response_model=GenerateResponse,
    summary="Brique #1 — Génération de données financières synthétiques",
    description=(
        "Génère l'ensemble des tables transactionnelles et dimensionnelles "
        "(entreprise, filiales, produits, clients, commandes, factures, paiements, "
        "SAV, retours, avoirs, campagnes marketing…) selon un profil d'entreprise "
        "et un scénario économique (pessimiste/réaliste/optimiste)."
    ),
)
def endpoint_generate(req: GenerateRequest):
    try:
        _, resp = _run_generate(req)
        return resp
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ──────────────────────────── 2. POST /api/v1/features ─────────────────────

@app.post(
    "/api/v1/features",
    tags=["pipeline"],
    response_model=FeaturesResponse,
    summary="Brique #2 — Extraction et calcul des indicateurs financiers (KPIs)",
    description=(
        "Calcule les features journalières A+B+C+E (revenus, commandes, paiements, "
        "clients), les résumés D/G (catalogue, géographie), et les indicateurs de "
        "concentration. Réexécute la génération de données en interne pour disposer "
        "des tables sources."
    ),
)
def endpoint_features(req: FeaturesRequest):
    try:
        _, resp = _run_features(req)
        return resp
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ──────────────────────────── 3. POST /api/v1/forecast ─────────────────────

@app.post(
    "/api/v1/forecast",
    tags=["pipeline"],
    response_model=ForecastResponse,
    summary="Brique #3 — Prévision financière (Forecasting multi-horizon)",
    description=(
        "Entraîne, évalue (CV expanding-window 6 folds + gate O-01 : MASE < 0.8 ET "
        "couverture 90% ±2%) puis sert les prévisions quantiles (p05/p10/p25/p50/"
        "p75/p90/p95) sur chaque horizon demandé. Comparaison automatique de familles "
        "de modèles ('auto') ou famille fixée."
    ),
)
def endpoint_forecast(req: ForecastRequest):
    try:
        return _run_forecast(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ──────────────────────────── 4. POST /api/v1/risk ─────────────────────────

@app.post(
    "/api/v1/risk",
    tags=["pipeline"],
    response_model=RiskResponse,
    summary="Brique #4 — Évaluation du score de risque (Risk Engine)",
    description=(
        "Détecte le régime économique courant (HMM 4 états), simule 10 000 chemins "
        "Monte Carlo avec changement de régime, calcule VaR95/VaR99/ES95 à 30 jours, "
        "le drawdown historique maximum + durée, et les 4 scénarios prospectifs "
        "(base/stress/recovery/boom) à 90j (percentiles p10/p50/p90)."
    ),
)
def endpoint_risk(req: RiskRequest):
    try:
        return _run_risk(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


# ──────────────────────────── 5. POST /api/v1/pipeline/run-all ─────────────

@app.post(
    "/api/v1/pipeline/run-all",
    tags=["pipeline"],
    response_model=PipelineRunAllResponse,
    summary="Pipeline complet — Génération + Features + Forecasting + Risque, bout en bout",
    description=(
        "Exécute les 4 briques VERIS séquentiellement sur un même profil "
        "d'entreprise, en réutilisant à chaque étape le résultat de l'étape "
        "précédente (pas de régénération inutile). Retourne la réponse agrégée "
        "des 4 endpoints dans un seul payload JSON."
    ),
)
def endpoint_pipeline_run_all(req: PipelineRunAllRequest):
    t0 = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]
    try:
        dataset, gen_resp = _run_generate(req)
        feature_set, feat_resp = _run_features(req, dataset=dataset)

        forecast_req = ForecastRequest(
            **req.model_dump(exclude={"horizons", "model_family", "quantile_post_method", "risk_run_date_offset_from_end"}),
            horizons=req.horizons,
            model_family=req.model_family,
            quantile_post_method=req.quantile_post_method,
        )
        forecast_resp = _run_forecast(forecast_req, feature_set=feature_set)

        risk_req = RiskRequest(
            **req.model_dump(exclude={"horizons", "model_family", "quantile_post_method", "risk_run_date_offset_from_end"}),
            run_date_offset_from_end=req.risk_run_date_offset_from_end,
        )
        risk_resp = _run_risk(risk_req, feature_set=feature_set)

        total_duration = time.perf_counter() - t0
        return PipelineRunAllResponse(
            status="PIPELINE_COMPLETED",
            run_id=run_id,
            profile_summary={
                "type_entreprise": req.type_entreprise,
                "scenario": req.scenario,
                "horizon_jours": req.horizon_simulation_jours,
                "seed": req.seed,
                "ca_mensuel_base": req.ca_mensuel_base,
            },
            generate=gen_resp,
            features=feat_resp,
            forecast=forecast_resp,
            risk=risk_resp,
            total_duration_seconds=round(total_duration, 3),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
