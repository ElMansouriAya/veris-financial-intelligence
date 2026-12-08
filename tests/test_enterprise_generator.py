"""
tests/test_enterprise_generator.py

Fichier de test explicitement requis par VERIS_Brief_Contexte_Implementation.md
§6, point 1 ("Definition of Done") -- sans ce fichier, une session ne
peut pas annoncer la Session 3 "terminée et vérifiée" de façon crédible
(cf. l'écart déjà constaté une fois sur la Session 2).

Lancer avec : pytest tests/test_enterprise_generator.py -v
"""
import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile, SCENARIOS
from enterprise_generator.engine import generate
from enterprise_generator.validate import (
    check_referential_integrity,
    check_structural_constraints,
    check_scenario_calibration,
)

HORIZON_TEST = 150  # suffisant pour la validation statistique


@pytest.fixture(params=["pessimiste", "realiste", "optimiste"])
def dataset(request):
    profile = EnterpriseProfile(scenario=request.param, horizon_simulation_jours=HORIZON_TEST, seed=7)
    return generate(profile), profile


# ── 1. Intégrité référentielle (aucune FK orpheline) ──────────────────

def test_referential_integrity(dataset):
    ds, _ = dataset
    errors = check_referential_integrity(ds)
    assert not errors, "\n".join(errors)


# ── 2. Contraintes structurelles du §12 (pas de CHECK SQL derrière) ───

def test_structural_constraints_section_12(dataset):
    ds, _ = dataset
    errors = check_structural_constraints(ds)
    assert not errors, "\n".join(errors)


def test_retour_offre_id_produits_uniquement(dataset):
    """Retour.offre_id ne référence QUE dim_produit.produit_id (jamais
    un service) -- contrainte du DDL, cf. 03_Feature_Specification
    corrections D.3."""
    ds, _ = dataset
    if len(ds.retours) == 0:
        pytest.skip("Aucun retour généré sur cet horizon/seed")
    assert set(ds.retours["offre_id"]).issubset(set(ds.produits["produit_id"]))


def test_avoir_jamais_negatif_ni_superieur_a_facture(dataset):
    ds, _ = dataset
    if len(ds.avoirs) == 0:
        pytest.skip("Aucun avoir généré sur cet horizon/seed")
    assert (ds.avoirs["montant"] > 0).all()
    cumul = ds.avoirs.groupby("facture_id")["montant"].sum()
    montant_facture = ds.factures.set_index("facture_id")["montant_ttc"]
    assert (cumul <= montant_facture.reindex(cumul.index) + 0.01).all()


def test_commande_annulee_sans_facture(dataset):
    ds, _ = dataset
    annulees = set(ds.commandes.loc[ds.commandes["statut"] == "annulee", "commande_id"])
    assert not (annulees & set(ds.factures["commande_id"]))


# ── 3. Calibration par scénario (les cibles d'Olist ressortent bien) ──

def test_calibration_scenario(dataset):
    ds, profile = dataset
    errors = check_scenario_calibration(ds, profile.scenario_params)
    assert not errors, "\n".join(errors)


# ── 4. Scénario appliqué PAR-DESSUS le profil, jamais à sa place ──────

def test_meme_profil_tourne_dans_les_3_scenarios():
    """Vérifie qu'un même profil (retail) produit un dataset valide dans
    les 3 scénarios, sans changement de code -- seul le paramètre
    `scenario` change."""
    for scenario in ["pessimiste", "realiste", "optimiste"]:
        profile = EnterpriseProfile(type_entreprise="retail", scenario=scenario, horizon_simulation_jours=180, seed=3)
        ds = generate(profile)
        assert len(ds.commandes) > 0, f"Aucune commande générée pour scenario={scenario}"


def test_genericite_retail_vs_saas():
    """Preuve de généricité (CDC 11.1) au-delà d'un seul profil : le
    même moteur, piloté uniquement par EnterpriseProfile, doit produire
    des structures cohérentes et DIFFÉRENTES pour 2 profils distincts --
    pas juste tourner sans erreur, mais respecter les contraintes
    structurelles propres à chaque profil (SaaS : aucun produit
    physique, aucun incident de livraison)."""
    for scenario in ["pessimiste", "realiste", "optimiste"]:
        retail = generate(EnterpriseProfile(type_entreprise="retail", scenario=scenario, horizon_simulation_jours=150, seed=4))
        saas = generate(EnterpriseProfile(type_entreprise="saas", scenario=scenario, horizon_simulation_jours=150, seed=4))

        assert not check_referential_integrity(retail)
        assert not check_referential_integrity(saas)
        assert not check_structural_constraints(retail)
        assert not check_structural_constraints(saas)

        # SaaS : structurellement pas de produit ni d'incident de livraison
        assert len(saas.produits) == 0
        assert (saas.lignes_commande["type_offre"] == "produit").sum() == 0
        assert len(saas.incidents_livraison) == 0

        # Retail : a bien des produits et des incidents (comportement inchangé)
        assert len(retail.produits) > 0
        assert (retail.lignes_commande["type_offre"] == "produit").sum() > 0

        # Le panier SaaS (valeur d'engagement) doit être nettement plus
        # élevé que le panier retail (article unitaire) -- signe que les
        # paramètres structurels du profil sont bien pris en compte, pas
        # juste ignorés silencieusement.
        assert saas.commandes["montant_total_contractuel"].mean() > retail.commandes["montant_total_contractuel"].mean()


def test_ordre_economique_pessimiste_reel_optimiste():
    """Le niveau de friction doit suivre l'ordre économique attendu :
    Pessimiste >= Réel >= Optimiste, sur au moins 2 indicateurs
    indépendants (annulation, incident)."""
    taux = {}
    for scenario in ["pessimiste", "realiste", "optimiste"]:
        profile = EnterpriseProfile(scenario=scenario, horizon_simulation_jours=HORIZON_TEST, seed=11)
        ds = generate(profile)
        taux[scenario] = {
            "annulation": (ds.commandes["statut"] == "annulee").mean(),
            "incident": len(ds.incidents_livraison) / max((ds.commandes["statut"] == "validee").sum(), 1),
        }
    assert taux["pessimiste"]["annulation"] > taux["realiste"]["annulation"] > taux["optimiste"]["annulation"]
    assert taux["pessimiste"]["incident"] > taux["realiste"]["incident"] > taux["optimiste"]["incident"]


# ── 5. Reproductibilité (CDC 11.4) ─────────────────────────────────────

def test_reproductibilite_meme_seed():
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=180, seed=99)
    ds1 = generate(profile)
    ds2 = generate(profile)
    pd.testing.assert_frame_equal(
        ds1.commandes.reset_index(drop=True), ds2.commandes.reset_index(drop=True)
    )


# ── 6. Pas de fuite de la vérité terrain dans les tables sources ──────

def test_ground_truth_absente_des_tables_sources(dataset):
    ds, _ = dataset
    for name in ["entreprise", "filiales", "produits", "services", "canaux", "clients",
                 "commandes", "lignes_commande", "factures", "paiements",
                 "incidents_livraison", "sav", "retours", "avoirs"]:
        cols = getattr(ds, name).columns
        assert "regime" not in cols, f"{name} contient la vérité terrain 'regime' -- fuite interdite"


# ── 7. macro/sentiment non-causaux (contrainte non-négociable §5.1) ───

def test_macro_absent_du_calcul_transactionnel():
    """Vérifie STRUCTURELLEMENT (pas juste par grep de code) qu'aucune
    des tables générées ne porte de colonne macro/sentiment -- ces
    signaux, s'ils existent un jour ici, doivent rester des témoins
    externes (clean.ext_macro), jamais des colonnes de la chaîne
    transactionnelle elle-même."""
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=90, seed=5)
    ds = generate(profile)
    for name in ["commandes", "lignes_commande", "factures", "paiements"]:
        cols = {c.lower() for c in getattr(ds, name).columns}
        assert not (cols & {"macro", "sentiment", "ipc", "pmi"}), (
            f"{name} référence un signal macro/sentiment -- viole la décision Phase 7 "
            f"(témoins non-causaux, cf. brief §5.1)"
        )
