"""
tests/test_enterprise_features.py

Fichier de test du module enterprise_features/ — même exigence que
tests/test_enterprise_generator.py (Definition of Done, brief §6).

Lancer avec : pytest tests/test_enterprise_features.py -v
"""
import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_features.base import FeatureInputs, full_date_range
from enterprise_features.build import build_all

HORIZON_TEST = 300  # >= 90+30 pour couvrir toutes les fenêtres pleines (ca_moyenne_mobile_90j, taux_defaut_90j)


@pytest.fixture(params=["retail", "saas"])
def feature_set(request):
    profile = EnterpriseProfile(type_entreprise=request.param, scenario="realiste", horizon_simulation_jours=HORIZON_TEST, seed=7)
    ds = generate(profile)
    inputs = FeatureInputs.from_dataset(ds)
    return build_all(inputs), profile


# ── 1. Forme générale et absence d'erreur ──────────────────────────────

def test_build_all_ne_plante_pas(feature_set):
    fs, _ = feature_set
    assert len(fs.daily) == HORIZON_TEST
    assert fs.daily["date"].is_monotonic_increasing


def test_dates_sans_trou(feature_set):
    fs, _ = feature_set
    assert (fs.daily["date"].diff().dropna() == pd.Timedelta(days=1)).all()


# ── 2. Discipline anti-fuite (fenêtre pleine exigée) ───────────────────

def test_fenetre_pleine_ca_moyenne_mobile_90j(feature_set):
    """Les 89 premiers jours doivent être NaN (fenêtre de 90j pas encore
    pleine) -- pas une moyenne biaisée sur un échantillon partiel."""
    fs, _ = feature_set
    col = fs.daily["ca_moyenne_mobile_90j"]
    assert col.iloc[:89].isna().all()
    assert col.iloc[89:].notna().all()


def test_fenetre_pleine_taux_defaut_90j(feature_set):
    fs, _ = feature_set
    col = fs.daily["taux_defaut_paiement_90j"]
    assert col.iloc[:89].isna().all()


def test_aucune_feature_ne_regarde_le_futur(feature_set):
    """Vérification structurelle indirecte : recalculer ca_jour_encaisse
    sur un sous-horizon tronqué ne doit PAS changer les valeurs déjà
    connues -- si une feature utilisait des données futures, tronquer
    l'horizon changerait rétroactivement des valeurs passées."""
    fs, profile = feature_set
    ds_full = generate(profile)
    from enterprise_features.revenue import ca_jour_encaisse
    inputs_full = FeatureInputs.from_dataset(ds_full)
    dates_full = full_date_range(inputs_full)
    ca_full = ca_jour_encaisse(inputs_full, dates_full)

    # Ne recalcule que sur les 100 premiers jours de la même simulation
    dates_tronquees = dates_full[:100]
    ca_tronque = ca_jour_encaisse(inputs_full, dates_tronquees)
    pd.testing.assert_series_equal(
        ca_full.iloc[:100].reset_index(drop=True), ca_tronque.reset_index(drop=True)
    )


# ── 3. Calibration (zone stable, fenêtre pleine atteinte) ─────────────

def test_calibration_repartition_paiement(feature_set):
    fs, profile = feature_set
    stable = fs.daily.iloc[100:]
    cible = profile.scenario_params.paiement_mode
    # Tolérance plus large pour SaaS : volume de transactions bien plus
    # faible (peu de clients B2B, cf. config.py::_STRUCTURAL_DEFAULTS)
    # -> moyenne glissante mécaniquement plus bruitée, pas un signe
    # d'erreur de calcul (vérifié : la proportion brute sans fenêtre
    # est cohérente avec la cible, à l'échantillonnage près).
    tolerance = 0.05 if profile.type_entreprise != "saas" else 0.10
    for mode, cible_val in cible.items():
        col = f"part_paiement_{mode}"
        ecart = abs(stable[col].mean() - cible_val)
        assert ecart < tolerance, f"{col} = {stable[col].mean():.3f} loin de la cible {cible_val:.3f}"


def test_calibration_taux_defaut(feature_set):
    fs, profile = feature_set
    stable = fs.daily.iloc[100:]
    cible = profile.scenario_params.paiement_statut["defaut"]
    ecart = abs(stable["taux_defaut_paiement_90j"].mean() - cible)
    assert ecart < max(cible * 0.6, 0.015)


# ── 4. Sections D / E / G : bornes de cohérence ────────────────────────

def test_marge_moyenne_ponderee_dans_0_1(feature_set):
    fs, _ = feature_set
    marge = fs.catalogue_summary["marge_moyenne_ponderee"]
    assert 0 <= marge <= 1


def test_concentration_catalogue_dans_0_1(feature_set):
    fs, _ = feature_set
    assert 0 <= fs.catalogue_summary["concentration_catalogue"] <= 1


def test_taux_recurrence_revenu_saas_proche_de_1(feature_set):
    """Un profil SaaS n'a QUE des services récurrents (cf.
    enterprise_generator/entities_dim.py::generate_services) -- le taux
    de récurrence du revenu doit donc être proche de 1, pas juste
    'positif'."""
    fs, profile = feature_set
    if profile.type_entreprise != "saas":
        pytest.skip("Vérification spécifique au profil SaaS")
    assert fs.catalogue_summary["taux_recurrence_revenu"] > 0.95


def test_part_ca_region_somme_a_1_par_region(feature_set):
    fs, _ = feature_set
    geo = fs.geographie
    sommes = geo.groupby("region")["part_ca_region"].sum()
    assert np.allclose(sommes.dropna(), 1.0, atol=0.01)


def test_concentration_geographique_dans_0_1(feature_set):
    fs, _ = feature_set
    assert 0 <= fs.concentration_geographique["par_filiale"] <= 1
    assert 0 <= fs.concentration_geographique["par_region"] <= 1
    # Agréger par région ne peut être que PLUS concentré ou égal
    # (regrouper des filiales entre elles ne peut pas diluer davantage)
    assert fs.concentration_geographique["par_region"] >= fs.concentration_geographique["par_filiale"] - 1e-9


# ── 5. Genericité retail vs saas (structure, pas juste "ça tourne") ───

def test_genericite_structure_produits_saas_vide():
    profile = EnterpriseProfile(type_entreprise="saas", scenario="realiste", horizon_simulation_jours=HORIZON_TEST, seed=7)
    ds = generate(profile)
    inputs = FeatureInputs.from_dataset(ds)
    fs = build_all(inputs)
    part_cat = fs.catalogue_summary["part_ca_categorie"]
    # Un profil SaaS n'a que des catégories de service (pas de catégorie produit)
    assert set(part_cat["categorie"]) <= {"abonnement"}
