from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


TypeEntreprise = Literal["retail", "saas", "services", "industrie"]
Scenario = Literal["pessimiste", "realiste", "optimiste"]
ModelFamily = Literal["auto", "lightgbm", "xgboost", "gradient_boosting"]
QuantilePostMethod = Literal["cascade_softplus", "rearrange_chernozhukov", "none"]


# ───────────────────────────── Requêtes partagées (profil entreprise) ──────────────────────────────


class EnterpriseProfileRequest(BaseModel):
    """Paramètres de base communs à toutes les briques (profil d'entreprise).
    Reproduit les champs de enterprise_generator.config.EnterpriseProfile."""

    model_config = {"json_schema_extra": {"example": {
        "type_entreprise": "retail",
        "scenario": "realiste",
        "horizon_simulation_jours": 730,
        "nb_produits": 12,
        "nb_services": 3,
        "nb_canaux": 4,
        "nb_filiales": 3,
        "ca_mensuel_base": 250000.0,
        "seed": 42,
    }}}

    type_entreprise: TypeEntreprise = Field(default="retail", description="Type d'activité de l'entreprise")
    scenario: Scenario = Field(default="realiste", description="Scénario économique appliqué au-dessus du profil")
    horizon_simulation_jours: int = Field(default=730, ge=60, description="Durée de simulation en jours")
    nb_produits: int = Field(default=12, ge=0, description="Taille du catalogue produits (0 = SaaS sans produit physique)")
    nb_services: int = Field(default=3, ge=0, description="Nombre de services complémentaires")
    nb_canaux: int = Field(default=4, ge=1, description="Nombre de canaux de vente/acquisition")
    nb_filiales: int = Field(default=3, ge=1, description="Nombre de filiales / zones géographiques")
    ca_mensuel_base: float = Field(default=250_000.0, gt=0, description="Chiffre d'affaires mensuel de base cible")
    seed: int = Field(default=42, description="Graine aléatoire pour la reproductibilité")
    budget_marketing_pct_ca: float = Field(default=0.08, ge=0, le=0.5, description="Budget marketing (% du CA mensuel)")
    pays_disponibles: list[str] = Field(default_factory=lambda: ["France", "Belgique", "Espagne"])
    concentration_geo_cible: float = Field(default=0.15, ge=0, le=1, description="Indice de Herfindahl cible pour la concentration géographique")
    part_lignes_produit: Optional[float] = Field(default=None, ge=0, le=1)
    segment_taux_acquisition_jour: Optional[float] = Field(default=None, gt=0)
    segment_taux_churn_mensuel: Optional[float] = Field(default=None, ge=0, le=1)
    segment_valeur_moyenne_commande: Optional[float] = Field(default=None, gt=0)
    incident_livraison_applicable: Optional[bool] = Field(default=None)


# ───────────────────────────── 1. Génération ──────────────────────────────


class GenerateRequest(EnterpriseProfileRequest):
    """POST /api/v1/generate — requête de génération de données financières synthétiques."""
    pass


class GenerateRowCounts(BaseModel):
    entreprise: int
    filiales: int
    produits: int
    services: int
    canaux: int
    campagnes: int
    marketing: int
    clients: int
    commandes: int
    lignes_commande: int
    factures: int
    paiements: int
    incidents_livraison: int
    sav: int
    retours: int
    avoirs: int


class GenerateResponse(BaseModel):
    status: Literal["GENERATED"]
    type_entreprise: TypeEntreprise
    scenario: Scenario
    seed: int
    horizon_jours: int
    premiere_date: str
    derniere_date: str
    row_counts: GenerateRowCounts


# ───────────────────────────── 2. Features ──────────────────────────────


class FeaturesRequest(EnterpriseProfileRequest):
    """POST /api/v1/features — calcul et extraction des indicateurs financiers (KPIs)."""
    pass


class DailyRevenuePoint(BaseModel):
    date: str
    ca_net_apres_frictions: float


class FeaturesResponse(BaseModel):
    status: Literal["COMPUTED"]
    type_entreprise: TypeEntreprise
    scenario: Scenario
    n_jours_couverture: int
    daily_features_lignes: int
    daily_features_colonnes: int
    daily_feature_columns: list[str]
    daily_revenue: list[DailyRevenuePoint] = Field(default_factory=list)
    catalogue_summary: dict
    clients_summary: dict
    concentration_geographique: dict


# ───────────────────────────── 3. Forecasting ──────────────────────────────


class ForecastRequest(EnterpriseProfileRequest):
    """POST /api/v1/forecast — lancement du modèle de prévision financière."""

    model_config = {"json_schema_extra": {"example": {
        **EnterpriseProfileRequest.model_config["json_schema_extra"]["example"],
        "horizons": [30, 60, 90],
        "model_family": "auto",
        "quantile_post_method": "cascade_softplus",
    }}}

    horizons: list[int] = Field(default_factory=lambda: [30, 60, 90], description="Horizons de prévision en jours")
    model_family: ModelFamily = Field(default="auto", description="'auto' = comparaison et choix du meilleur, ou nom d'une famille")
    quantile_post_method: QuantilePostMethod = Field(default="cascade_softplus", description="Post-traitement des quantiles")


class ForecastHorizonResult(BaseModel):
    horizon: int
    status: Literal["SERVED", "TRAINED", "GATE_FAILED_NOT_SERVED", "INSUFFICIENT_DATA", "SKIPPED_INSUFFICIENT_LIVE_HISTORY"]
    model_family: Optional[str] = None
    date_reference: Optional[str] = None
    p05_90pct: Optional[float] = None
    p10: Optional[float] = None
    p25: Optional[float] = None
    p50: Optional[float] = None
    p75: Optional[float] = None
    p90: Optional[float] = None
    p95_90pct: Optional[float] = None
    mase_mean: Optional[float] = None
    mase_ratio_to_naive: Optional[float] = None
    coverage_90_mean: Optional[float] = None
    passed_gate: Optional[bool] = None
    raw_disagreement: Optional[bool] = None
    n_rows: Optional[int] = None
    note: Optional[str] = None


class ForecastResponse(BaseModel):
    status: Literal["DONE"]
    type_entreprise: TypeEntreprise
    scenario: Scenario
    model_family_strategy: str
    quantile_post_method: str
    horizons: list[int]
    results: list[ForecastHorizonResult]


# ───────────────────────────── 4. Risque ──────────────────────────────


class RiskRequest(EnterpriseProfileRequest):
    """POST /api/v1/risk — évaluation et calcul du score de risque."""

    model_config = {"json_schema_extra": {"example": {
        **EnterpriseProfileRequest.model_config["json_schema_extra"]["example"],
        "run_date_offset_from_end": 0,
    }}}

    run_date_offset_from_end: int = Field(default=0, ge=0, description="Décalage (en jours avant la fin de l'historique) pour la date d'évaluation du risque")


class RiskResponse(BaseModel):
    status: Literal["COMPUTED", "INSUFFICIENT_DATA"]
    type_entreprise: TypeEntreprise
    scenario: Scenario
    run_date: Optional[str] = None
    n_days_history: Optional[int] = None
    label_regime: Optional[str] = None
    probabilite_etat_stress: Optional[float] = None
    current_ca: Optional[float] = None
    ca_median_30d: Optional[float] = None
    risk_score: Optional[float] = None
    var_95: Optional[float] = None
    var_99: Optional[float] = None
    es_95: Optional[float] = None
    drawdown_max: Optional[float] = None
    duree_drawdown: Optional[float] = None
    scenarios: Optional[dict] = None


class DashboardRequest(EnterpriseProfileRequest):
    risk_run_date_offset_from_end: int = Field(default=0, ge=0)


class DashboardResponse(BaseModel):
    status: Literal["DASHBOARD_READY"]
    features: FeaturesResponse
    risk: RiskResponse


# ───────────────────────────── 5. Pipeline complet ──────────────────────────────


class PipelineRunAllRequest(EnterpriseProfileRequest):
    """POST /api/v1/pipeline/run-all — exécution du pipeline VERIS complet en une requête."""

    horizons: list[int] = Field(default_factory=lambda: [30, 60, 90, 120, 180, 270])
    model_family: ModelFamily = Field(default="auto")
    quantile_post_method: QuantilePostMethod = Field(default="cascade_softplus")
    risk_run_date_offset_from_end: int = Field(default=0, ge=0)


class PipelineRunAllResponse(BaseModel):
    status: Literal["PIPELINE_COMPLETED"]
    run_id: str
    profile_summary: dict
    generate: GenerateResponse
    features: FeaturesResponse
    forecast: ForecastResponse
    risk: RiskResponse
    total_duration_seconds: float
