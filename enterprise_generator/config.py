"""
Configuration du générateur du schéma Entreprise (Session 3).

Principe de conception (cf. VERIS_Brief_Contexte_Implementation.md §5) :
- Un SCÉNARIO (pessimiste/realiste/optimiste) est un delta appliqué
  PAR-DESSUS un PROFIL (retail/saas/...), jamais un remplacement. Le
  même EnterpriseProfile(type_entreprise="retail") doit pouvoir tourner
  dans les 3 scénarios sans dupliquer de code.
- Toutes les valeurs par défaut ci-dessous reprennent LITTÉRALEMENT
  03_Business_Scenario_Rules_v3_Session3.md — ne pas les modifier sans mettre à
  jour ce document en parallèle.
- Ce module n'importe PAS synthetic/config.py pour éviter tout couplage
  circulaire, mais réutilise les mêmes types de mécanisme (régime,
  saisonnalité) au niveau du moteur (engine.py), pas ici.

N'utilise que la bibliothèque standard (dataclasses) plutôt que pydantic :
le reste du dépôt utilise pydantic (synthetic/config.py), mais cet
environnement de développement n'a pas d'accès réseau pour l'installer.
La conversion dataclass -> pydantic.BaseModel est mécanique si l'équipe
veut une seule convention dans tout le repo (mêmes noms de champs,
mêmes valeurs par défaut, juste changer la classe de base).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

TypeEntreprise = Literal["retail", "saas", "services", "industrie"]
Scenario = Literal["pessimiste", "realiste", "optimiste"]


@dataclass
class ScenarioParams:
    """Un jeu complet de paramètres scénarisés — cf. 03_Business_Scenario_Rules_v3_Session3.md §13."""

    # §1 — Commande.statut
    commande_statut: dict[str, float] = field(
        default_factory=lambda: {"validee": 0.994, "annulee": 0.006}
    )
    # §2 — Ligne_Commande
    lignes_par_commande_moyenne: float = 1.14
    # §5bis — panier moyen (multiplicateur appliqué à SegmentParams.valeur_moyenne_commande)
    panier_moyen_mult: float = 1.00
    # §5ter — réachat (probabilité mensuelle qu'un client actif recommande)
    taux_reachat_mensuel: float = 0.22
    # §4 — Paiement.mode_paiement
    paiement_mode: dict[str, float] = field(
        default_factory=lambda: {"direct": 0.315, "tranches": 0.496, "differe": 0.189}
    )
    paiement_tranches_moyenne: float = 4.75
    paiement_tranches_max: int = 24
    # §4 — Paiement.statut
    paiement_statut: dict[str, float] = field(
        default_factory=lambda: {"paye": 0.87, "en_retard": 0.08, "defaut": 0.02, "planifie": 0.03}
    )
    # §6 — Incident_Livraison
    incident_frequence: float = 0.071
    incident_resolu_taux: float = 0.85
    incident_delai_impact_jours: float = 10.0
    incident_type_repartition: dict[str, float] = field(
        default_factory=lambda: {"retard": 0.70, "dommage": 0.15, "perte": 0.10, "adresse_incorrecte": 0.05}
    )
    # §7 — SAV
    sav_frequence: float = 0.06
    sav_cout_interne_moyen: float = 15.0
    sav_statut: dict[str, float] = field(
        default_factory=lambda: {"resolu": 0.80, "escalade": 0.15, "ouvert": 0.05}
    )
    sav_delai_resolution_jours: float = 4.0
    # §8 — Retour
    retour_frequence: float = 0.04
    retour_motif: dict[str, float] = field(
        default_factory=lambda: {"insatisfaction": 0.45, "defaut": 0.30, "erreur_commande": 0.15, "autre": 0.10}
    )
    # §9 — Avoir
    avoir_frequence: float = 0.04
    avoir_motif: dict[str, float] = field(
        default_factory=lambda: {"retour": 0.55, "geste_commercial": 0.25, "erreur_facturation": 0.15, "autre": 0.05}
    )
    # §11 — Satisfaction (Option A retenue) : écart cible (points sur 5)
    # entre une commande sans incident et une commande avec incident.
    satisfaction_ecart_cible: float = 2.06
    satisfaction_base: float = 4.31  # note "sans friction" [Calibré Olist]

    # Facture.statut (fenêtre de règlement complète)
    facture_statut: dict[str, float] = field(
        default_factory=lambda: {
            "payee": 0.87, "partiellement_payee": 0.03, "en_retard": 0.07,
            "annulee": 0.01, "emise": 0.02,
        }
    )


# ── Les 3 scénarios, valeurs reprises de 03_Business_Scenario_Rules_v3_Session3.md §13 ──

SCENARIOS: dict[Scenario, ScenarioParams] = {
    "realiste": ScenarioParams(),  # = les valeurs par défaut ci-dessus
    "pessimiste": ScenarioParams(
        commande_statut={"validee": 0.95, "annulee": 0.05},
        lignes_par_commande_moyenne=1.05,
        panier_moyen_mult=0.85,
        taux_reachat_mensuel=0.14,
        paiement_mode={"direct": 0.18, "tranches": 0.58, "differe": 0.24},
        paiement_tranches_moyenne=7.5,
        paiement_tranches_max=30,
        paiement_statut={"paye": 0.68, "en_retard": 0.20, "defaut": 0.07, "planifie": 0.05},
        incident_frequence=0.13,
        incident_resolu_taux=0.65,
        incident_delai_impact_jours=15.0,
        sav_frequence=0.11,
        sav_cout_interne_moyen=25.0,
        sav_statut={"resolu": 0.60, "escalade": 0.30, "ouvert": 0.10},
        sav_delai_resolution_jours=8.0,
        retour_frequence=0.09,
        retour_motif={"insatisfaction": 0.55, "defaut": 0.25, "erreur_commande": 0.12, "autre": 0.08},
        avoir_frequence=0.09,
        avoir_motif={"retour": 0.50, "geste_commercial": 0.35, "erreur_facturation": 0.10, "autre": 0.05},
        facture_statut={
            "payee": 0.68, "partiellement_payee": 0.08, "en_retard": 0.17,
            "annulee": 0.05, "emise": 0.02,
        },
    ),
    "optimiste": ScenarioParams(
        commande_statut={"validee": 0.997, "annulee": 0.003},
        lignes_par_commande_moyenne=1.6,
        panier_moyen_mult=1.15,
        taux_reachat_mensuel=0.29,
        paiement_mode={"direct": 0.48, "tranches": 0.35, "differe": 0.17},
        paiement_tranches_moyenne=3.0,
        paiement_tranches_max=12,
        paiement_statut={"paye": 0.95, "en_retard": 0.035, "defaut": 0.005, "planifie": 0.01},
        incident_frequence=0.03,
        incident_resolu_taux=0.95,
        incident_delai_impact_jours=4.0,
        sav_frequence=0.03,
        sav_cout_interne_moyen=10.0,
        sav_statut={"resolu": 0.92, "escalade": 0.05, "ouvert": 0.03},
        sav_delai_resolution_jours=2.0,
        retour_frequence=0.02,
        retour_motif={"insatisfaction": 0.30, "defaut": 0.35, "erreur_commande": 0.20, "autre": 0.15},
        avoir_frequence=0.02,
        avoir_motif={"retour": 0.60, "geste_commercial": 0.15, "erreur_facturation": 0.20, "autre": 0.05},
        facture_statut={
            "payee": 0.95, "partiellement_payee": 0.01, "en_retard": 0.025,
            "annulee": 0.005, "emise": 0.01,
        },
    ),
}


@dataclass
class EnterpriseProfile:
    """Profil d'entreprise + scénario sélectionné. Reste volontairement
    proche de synthetic.config.BusinessProfile dans l'esprit (mêmes
    noms de champs Phase 1) pour que les deux profils restent lisibles
    côte à côte."""

    type_entreprise: TypeEntreprise = "retail"
    scenario: Scenario = "realiste"
    horizon_simulation_jours: int = 730
    nb_produits: int = 12
    nb_services: int = 3
    nb_canaux: int = 4
    nb_filiales: int = 3
    ca_mensuel_base: float = 250_000.0
    seed: int = 42

    # Marketing/Campagne : HORS PÉRIMÈTRE de 03_Business_Scenario_Rules_v3_Session3.md
    # (catégorie F, explicitement non traitée par le document) -- donc
    # [Estimation métier -- non calibrée], pas une valeur du document comme
    # les autres. Réutilise directement synthetic/marketing.py (Hill +
    # Adstock, déjà validé Phase 2/7) comme générateur de paramètres pour
    # l'intensité de commande, pas comme formule directe du CA -- même
    # principe que régime/saisonnalité déjà en place dans _generate_base.
    budget_marketing_pct_ca: float = 0.08  # [Estimation métier -- non calibrée], repris de synthetic/config.py

    # Géographie : PARAMÈTRE DE PROFIL, pas de scénario (cf. §10 — ne
    # jamais faire dépendre ceci du scénario Pessimiste/Réel/Optimiste).
    pays_disponibles: list[str] = field(default_factory=lambda: ["France", "Belgique", "Espagne"])
    concentration_geo_cible: float = 0.15  # indice de Herfindahl visé (repère Olist non généralisable : 0.196)

    # ── Paramètres STRUCTURELS dépendant du type d'entreprise ──
    # (PROFIL, pas scénario — un axe orthogonal, cf. §0/brief §5.4).
    # Laissés à None par défaut : résolus dans __post_init__ selon
    # type_entreprise si l'appelant ne les fixe pas explicitement.
    part_lignes_produit: float | None = None  # ratio produit/(produit+service) dans Ligne_Commande
    segment_taux_acquisition_jour: float | None = None
    segment_taux_churn_mensuel: float | None = None
    segment_valeur_moyenne_commande: float | None = None
    incident_livraison_applicable: bool | None = None  # False -> pas de service physique à livrer

    def __post_init__(self) -> None:
        defaults = _STRUCTURAL_DEFAULTS[self.type_entreprise]
        for field_name, default_value in defaults.items():
            if getattr(self, field_name) is None:
                setattr(self, field_name, default_value)

    @property
    def scenario_params(self) -> ScenarioParams:
        return SCENARIOS[self.scenario]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EnterpriseProfile":
        with open(path) as f:
            raw = yaml.safe_load(f)
        scenario = raw.pop("scenario", "realiste")
        raw.pop("scenarios", None)  # les blocs scenarios: sont fixes, cf. SCENARIOS ci-dessus
        return cls(scenario=scenario, **raw)


# ── Valeurs structurelles par défaut, PAR TYPE D'ENTREPRISE (profil, pas scénario) ──
# Non calibrées sur Olist (Olist = retail uniquement) -- estimations
# métier raisonnables, à valider comme le reste des paramètres non
# calibrés de 03_Business_Scenario_Rules_v3_Session3.md.
_STRUCTURAL_DEFAULTS: dict[str, dict] = {
    "retail": dict(
        part_lignes_produit=0.90,
        segment_taux_acquisition_jour=3.5,
        segment_taux_churn_mensuel=0.08,
        segment_valeur_moyenne_commande=65.0,
        incident_livraison_applicable=True,
    ),
    "saas": dict(
        part_lignes_produit=0.0,   # pas de bien physique -> uniquement des Service (abonnements)
        segment_taux_acquisition_jour=0.4,   # cycle B2B, acquisition beaucoup plus rare que du retail B2C
        segment_taux_churn_mensuel=0.03,     # churn SaaS typiquement plus bas qu'un churn retail B2C
        segment_valeur_moyenne_commande=420.0,  # panier = valeur d'engagement, pas un article unitaire
        incident_livraison_applicable=False,  # rien à livrer physiquement
    ),
    "services": dict(
        part_lignes_produit=0.15,
        segment_taux_acquisition_jour=0.8,
        segment_taux_churn_mensuel=0.05,
        segment_valeur_moyenne_commande=800.0,
        incident_livraison_applicable=False,
    ),
    "industrie": dict(
        part_lignes_produit=0.95,
        segment_taux_acquisition_jour=0.08,
        segment_taux_churn_mensuel=0.015,
        segment_valeur_moyenne_commande=3200.0,
        incident_livraison_applicable=True,
    ),
}
