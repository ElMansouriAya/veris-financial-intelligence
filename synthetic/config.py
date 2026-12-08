from __future__ import annotations
"""
BusinessProfile — the genericity seam (CDC 11.1).

Design constraint: the Phase 1 business_profile.yaml (8 simple fields:
type_entreprise, horizon_simulation_jours, nb_produits, nb_canaux,
ca_mensuel_base, regime_switching, chocs_externes, niveau_bruit, seed)
must keep working UNCHANGED. Every field added here for the detailed
generator mechanics (transition matrices, Hill/Adstock params, cohort
rates...) is optional with a sensible default, either hardcoded or
derived from the simple fields at validation time. This is what lets us
add generator sophistication without asking the user to hand-tune 40
parameters just to regenerate the same dataset they already had.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

TypeEntreprise = Literal["retail", "saas", "services", "industrie"]
RegimeName = Literal["croissance", "stable", "stress", "recuperation"]


class RegimeParams(BaseModel):
    """4-state Markov chain driving the macro CA multiplier.
    Diagonal-dominant transition matrix -> regimes persist for weeks/months,
    not flicker day to day (matches real business-cycle behavior)."""

    etats: list[RegimeName] = ["croissance", "stable", "stress", "recuperation"]
    matrice_transition: list[list[float]] = Field(
        default=[
            [0.985, 0.010, 0.003, 0.002],  # from croissance
            [0.008, 0.980, 0.010, 0.002],  # from stable
            [0.003, 0.012, 0.960, 0.025],  # from stress
            [0.010, 0.020, 0.005, 0.965],  # from recuperation
        ]
    )
    multiplicateur_ca: dict[RegimeName, float] = Field(
        default={"croissance": 1.08, "stable": 1.00, "stress": 0.82, "recuperation": 1.03}
    )

    @model_validator(mode="after")
    def _validate_matrix(self) -> "RegimeParams":
        n = len(self.etats)
        m = self.matrice_transition
        if len(m) != n or any(len(row) != n for row in m):
            raise ValueError(f"matrice_transition must be {n}x{n}")
        for i, row in enumerate(m):
            if abs(sum(row) - 1.0) > 1e-6:
                raise ValueError(f"transition row {i} must sum to 1.0, got {sum(row)}")
        return self


class ChannelParams(BaseModel):
    """Hill saturation + Adstock per marketing channel (CDC Table 5.1)."""

    alpha_decroissance: float = 0.7   # Hill shape — lower = sharper diminishing returns
    lambda_saturation: float = 0.35   # Adstock carryover decay (0=no memory, 1=infinite memory)
    beta_force: float = 1.0           # Channel strength multiplier, relative across channels


class SegmentParams(BaseModel):
    """Cohort dynamics per client segment (CDC 'Dynamique clients')."""

    taux_acquisition_jour: float   # expected new customers/day (Poisson mean)
    taux_churn_mensuel: float      # monthly churn probability per customer
    valeur_moyenne_commande: float  # EUR, average order value for this segment


class ShockParams(BaseModel):
    """External shocks: Poisson arrival + LogNormal magnitude (CDC Table 5.1)."""

    taux_choc_jour: float = 0.02      # ~1 shock every 50 days
    impact_mu: float = 0.0            # LogNormal underlying mean (in log-multiplier space)
    impact_sigma: float = 0.15
    proportion_negatif: float = 0.65  # most real-world shocks are negative (supply issues, PR crises)


class SentimentParams(BaseModel):
    """AR(1) media sentiment, mean-reverting, biased by current regime."""

    rho: float = 0.85    # autocorrelation
    sigma: float = 0.12  # innovation std
    biais_regime: dict[RegimeName, float] = Field(
        default={"croissance": 0.15, "stable": 0.0, "stress": -0.35, "recuperation": 0.05}
    )


class CostParams(BaseModel):
    pct_cout_fixe_du_ca_base: float = 0.35   # fixed cost as % of baseline monthly CA
    pct_variable: float = 0.42               # variable cost as % of realized CA
    bruit_gaussien_std: float = 0.03


class BusinessProfile(BaseModel):
    # ── Phase 1 fields — unchanged shape, unchanged defaults ──────────
    type_entreprise: TypeEntreprise = "retail"
    horizon_simulation_jours: int = Field(default=730, gt=0)
    nb_produits: int = Field(default=12, gt=0)
    nb_canaux: int = Field(default=4, gt=0)
    ca_mensuel_base: float = Field(default=250_000, gt=0)
    regime_switching: bool = True
    chocs_externes: bool = True
    niveau_bruit: float = Field(default=0.08, ge=0, le=1)
    seed: int = 42

    # ── Advanced params — all optional, sane defaults ─────────────────
    segments: dict[str, SegmentParams] = Field(
        default_factory=lambda: {
            "particulier": SegmentParams(
                taux_acquisition_jour=3.5, taux_churn_mensuel=0.08, valeur_moyenne_commande=65.0
            ),
            "pme": SegmentParams(
                taux_acquisition_jour=0.8, taux_churn_mensuel=0.04, valeur_moyenne_commande=420.0
            ),
            "grand_compte": SegmentParams(
                taux_acquisition_jour=0.08, taux_churn_mensuel=0.015, valeur_moyenne_commande=3200.0
            ),
        }
    )
    regime_params: RegimeParams = Field(default_factory=RegimeParams)
    shock_params: ShockParams = Field(default_factory=ShockParams)
    sentiment_params: SentimentParams = Field(default_factory=SentimentParams)
    cost_params: CostParams = Field(default_factory=CostParams)
    # One ChannelParams per canal, cycled/derived if fewer entries than nb_canaux
    channel_params: list[ChannelParams] = Field(
        default_factory=lambda: [
            ChannelParams(alpha_decroissance=0.65, lambda_saturation=0.40, beta_force=1.15),  # paid_search
            ChannelParams(alpha_decroissance=0.75, lambda_saturation=0.55, beta_force=0.85),  # social
            ChannelParams(alpha_decroissance=0.60, lambda_saturation=0.20, beta_force=1.00),  # email/organic
            ChannelParams(alpha_decroissance=0.80, lambda_saturation=0.65, beta_force=0.70),  # referral
        ]
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BusinessProfile":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)

    def channel_for(self, idx: int) -> ChannelParams:
        """Cycles through defined channel archetypes if nb_canaux > len(channel_params)."""
        return self.channel_params[idx % len(self.channel_params)]
