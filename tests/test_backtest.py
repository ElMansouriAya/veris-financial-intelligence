"""
tests/test_backtest.py — teste enterprise_forecasting.backtest.walk_forward_predictions
(prédiction sur toute la période, pas un point ponctuel).
"""
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all
from enterprise_forecasting.backtest import walk_forward_predictions, couverture_periode


@pytest.fixture(scope="module")
def wf_result():
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=730, seed=7)
    ds = generate(profile)
    fs = build_all(FeatureInputs.from_dataset(ds))
    return walk_forward_predictions(fs, horizon=30), fs


def test_couvre_une_part_substantielle_de_la_periode(wf_result):
    wf, fs = wf_result
    couverture = couverture_periode(fs, wf)
    assert couverture["part_couverte"] > 0.5, (
        f"Seulement {couverture['part_couverte']:.0%} de la période couverte -- "
        f"vérifier l'horizon de simulation (trop court pour 6 folds + calibration)"
    )


def test_six_folds_representes(wf_result):
    wf, _ = wf_result
    assert sorted(wf["fold"].unique().tolist()) == list(range(6))


def test_quantiles_ordonnes_au_sein_de_chaque_intervalle(wf_result):
    """p05 <= p10 <= p50 <= p90 <= p95 est garanti PAR CONSTRUCTION
    (cascade en écarts strictement positifs depuis P50, voir
    forecasting/monotonic_quantiles.py) -- pas par rearrangement
    (tenté avant, retiré : le taux de désordre a EMPIRIQUEMENT AUGMENTE
    quand on a essaye de faire venir tous les niveaux de la meme
    famille de modeles, 42-61% contre 30-40% avant). Vérifié à 100%
    après cascade, sans exception -- voir
    test_desordre_brut_est_mesure_pas_cache pour le taux AVANT cascade."""
    wf, _ = wf_result
    assert (wf["p05"] <= wf["p10"]).all()
    assert (wf["p10"] <= wf["p50"]).all()
    assert (wf["p50"] <= wf["p90"]).all()
    assert (wf["p90"] <= wf["p95"]).all()


def test_desordre_brut_est_mesure_pas_cache(wf_result):
    """Le taux de désordre RÉEL (avant cascade) est visible via la
    colonne etait_desordonne -- mesuré et jamais caché. Ce test vérifie
    que le taux mesuré est plausible (ni 0%, ce qui indiquerait que la
    colonne ne mesure plus rien, ni 100%, ce qui indiquerait un
    problème de câblage) -- pas qu'il est rare, qui serait une fausse
    promesse. Contrairement à l'ancien crossing_rate, ce taux ne bloque
    plus rien : ce qui est SERVI est toujours garanti correct."""
    wf, _ = wf_result
    taux_desordre_reel = wf["etait_desordonne"].mean()
    assert 0.0 < taux_desordre_reel < 1.0
    # Les colonnes SERVIES restent toujours monotones malgré le taux réel élevé
    assert (wf["p05"] <= wf["p10"]).all()
    assert (wf["p10"] <= wf["p50"]).all()
    assert (wf["p50"] <= wf["p90"]).all()
    assert (wf["p90"] <= wf["p95"]).all()


def test_target_date_toujours_apres_date(wf_result):
    wf, _ = wf_result
    assert ((wf["target_date"] - wf["date"]).dt.days == 30).all()


def test_pas_de_doublon_de_target_date(wf_result):
    wf, _ = wf_result
    assert wf["target_date"].is_unique


def test_couverture_intervalle_80_dans_une_zone_plausible(wf_result):
    wf, _ = wf_result
    couverture_reelle = ((wf["y_reel"] >= wf["p10"]) & (wf["y_reel"] <= wf["p90"])).mean()
    assert 0.55 < couverture_reelle < 0.98
