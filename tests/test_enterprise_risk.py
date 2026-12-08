"""
tests/test_enterprise_risk.py

Test de enterprise_risk/ -- même exigence que les fichiers de test
précédents. Vérifie que le branchement sur enterprise_features tient les
mêmes propriétés que risk/engine.py sur l'ancien schéma (ordre VaR/ES,
régime valide, drawdown non positif), pas juste que ça ne plante pas.

Lancer avec : pytest tests/test_enterprise_risk.py -v
"""
import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_risk.engine import compute_risk_metrics, MIN_HISTORY_DAYS, normalize_revenue_risk
from risk.regime_hmm import STATE_NAMES
from risk.monte_carlo import SCENARIOS


@pytest.mark.parametrize("current_revenue", [800.0, 850.0, 1000.0, 1100.0])
def test_risque_normal_reste_sous_le_seuil(current_revenue):
    risk_score, stress_probability = normalize_revenue_risk(current_revenue, 1000.0)
    assert 0.0 <= risk_score < 0.55
    assert 0.0 <= stress_probability <= 1.0


@pytest.mark.parametrize("current_revenue", [700.0, 650.0])
def test_baisse_revenue_importante_declenche_le_risque(current_revenue):
    risk_score, _ = normalize_revenue_risk(current_revenue, 1000.0)
    assert risk_score >= 0.60


@pytest.fixture(scope="module")
def retail_features():
    profile = EnterpriseProfile(type_entreprise="retail", scenario="realiste", horizon_simulation_jours=500, seed=7)
    ds = generate(profile)
    return build_all(FeatureInputs.from_dataset(ds))


@pytest.fixture(scope="module")
def risk_result(retail_features):
    run_date = retail_features.daily["date"].max()
    rng = np.random.default_rng(42)
    return compute_risk_metrics(retail_features, pd.Timestamp(run_date), rng=rng)


def test_status_computed_avec_historique_suffisant(risk_result):
    assert risk_result["status"] == "COMPUTED"


def test_insufficient_data_avec_historique_trop_court(retail_features):
    trop_tot = pd.Timestamp(retail_features.daily["date"].min()) + pd.Timedelta(days=MIN_HISTORY_DAYS - 10)
    result = compute_risk_metrics(retail_features, trop_tot)
    assert result["status"] == "INSUFFICIENT_DATA"


def test_regime_est_un_label_valide(risk_result):
    assert risk_result["label_regime"] in STATE_NAMES


def test_probabilite_stress_dans_0_1(risk_result):
    assert 0.0 <= risk_result["probabilite_etat_stress"] <= 1.0


def test_var99_plus_extreme_que_var95(risk_result):
    """VaR_99 doit être <= VaR_95 (queue plus extrême, perte potentielle
    au moins aussi grande) -- une propriété d'ordre, pas une coïncidence."""
    assert risk_result["var_99"] <= risk_result["var_95"]


def test_es95_au_moins_aussi_extreme_que_var95(risk_result):
    """L'Expected Shortfall (moyenne de la queue au-delà du VaR) doit
    être au moins aussi sévère que le VaR lui-même."""
    assert risk_result["es_95"] <= risk_result["var_95"]


def test_drawdown_max_non_positif(risk_result):
    assert risk_result["drawdown_max"] <= 0


def test_tous_les_scenarios_presents_avec_bonne_longueur(risk_result):
    assert set(risk_result["scenarios"].keys()) == set(SCENARIOS)
    for nom, chemins in risk_result["scenarios"].items():
        assert len(chemins["p10"]) == 90
        assert len(chemins["p50"]) == 90
        assert len(chemins["p90"]) == 90


def test_scenarios_p10_inferieur_a_p90_chaque_jour(risk_result):
    for nom, chemins in risk_result["scenarios"].items():
        p10 = np.array(chemins["p10"])
        p90 = np.array(chemins["p90"])
        assert (p10 <= p90).all(), f"scenario {nom}: p10 > p90 detecte"


def test_reproductibilite_meme_seed(retail_features):
    run_date = pd.Timestamp(retail_features.daily["date"].max())
    r1 = compute_risk_metrics(retail_features, run_date, rng=np.random.default_rng(0))
    r2 = compute_risk_metrics(retail_features, run_date, rng=np.random.default_rng(0))
    assert r1["label_regime"] == r2["label_regime"]
    assert r1["var_95"] == r2["var_95"]
    assert r1["drawdown_max"] == r2["drawdown_max"]
