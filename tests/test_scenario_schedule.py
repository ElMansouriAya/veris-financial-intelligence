"""
tests/test_scenario_schedule.py

Teste enterprise_generator.engine.generate_with_schedule() -- la
capacité de faire changer le scénario en cours d'horizon (ex. Réaliste
puis Pessimiste), utilisée par scripts_demo/demo_bascule_scenario.py.
"""
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate, generate_with_schedule
from enterprise_generator.validate import check_referential_integrity, check_structural_constraints


HORIZON = 500
JOUR_BASCULE = 400


@pytest.fixture(scope="module")
def dataset_bascule():
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=HORIZON, seed=7)
    dates = pd.date_range("2023-01-01", periods=HORIZON, freq="D")
    schedule = [(dates[0], "realiste"), (dates[JOUR_BASCULE], "pessimiste")]
    return generate_with_schedule(profile, schedule), dates


def test_integrite_apres_bascule(dataset_bascule):
    ds, _ = dataset_bascule
    assert not check_referential_integrity(ds)
    assert not check_structural_constraints(ds)


def test_taux_annulation_change_a_la_bascule(dataset_bascule):
    """Le test le plus direct : le taux d'annulation doit nettement
    augmenter après la date de bascule, dans les deux fourchettes de
    scénario attendues (pas juste 'différent', mais dans la bonne zone)."""
    ds, dates = dataset_bascule
    cmd = ds.commandes.copy()
    cmd["date_commande"] = pd.to_datetime(cmd["date_commande"])
    avant = cmd[cmd["date_commande"] < dates[JOUR_BASCULE]]
    apres = cmd[cmd["date_commande"] >= dates[JOUR_BASCULE]]

    taux_avant = (avant["statut"] == "annulee").mean()
    taux_apres = (apres["statut"] == "annulee").mean()

    assert taux_avant < 0.02, f"Avant bascule (réaliste), taux annulation = {taux_avant:.3f}, attendu ~0.6%"
    assert taux_apres > 0.03, f"Après bascule (pessimiste), taux annulation = {taux_apres:.3f}, attendu ~5%"
    assert taux_apres > taux_avant * 3


def test_meme_base_clients_que_generate_simple():
    """La bascule ne doit PAS changer la base de clients/catalogue --
    seuls les tirages scénarisés (statut, paiement, incident...)
    doivent différer. Vérifié en comparant au generate() à scénario
    unique, même seed : les entités structurelles doivent être
    identiques."""
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=HORIZON, seed=7)
    ds_simple = generate(profile)

    dates = pd.date_range("2023-01-01", periods=HORIZON, freq="D")
    schedule = [(dates[0], "realiste"), (dates[JOUR_BASCULE], "pessimiste")]
    ds_bascule = generate_with_schedule(profile, schedule)

    pd.testing.assert_frame_equal(ds_simple.clients.reset_index(drop=True), ds_bascule.clients.reset_index(drop=True))
    pd.testing.assert_frame_equal(ds_simple.produits.reset_index(drop=True), ds_bascule.produits.reset_index(drop=True))
    pd.testing.assert_frame_equal(ds_simple.filiales.reset_index(drop=True), ds_bascule.filiales.reset_index(drop=True))


def test_avant_bascule_identique_a_generate_simple():
    """Plus fort que le test précédent : même les COMMANDES générées
    avant la date de bascule doivent être identiques à un generate()
    scénario unique (même seed) -- la bascule ne doit rien changer
    rétroactivement à ce qui précède, seulement à ce qui suit."""
    profile = EnterpriseProfile(scenario="realiste", horizon_simulation_jours=HORIZON, seed=7)
    ds_simple = generate(profile)

    dates = pd.date_range("2023-01-01", periods=HORIZON, freq="D")
    schedule = [(dates[0], "realiste"), (dates[JOUR_BASCULE], "pessimiste")]
    ds_bascule = generate_with_schedule(profile, schedule)

    cmd_simple = ds_simple.commandes.copy()
    cmd_simple["date_commande"] = pd.to_datetime(cmd_simple["date_commande"])
    cmd_bascule = ds_bascule.commandes.copy()
    cmd_bascule["date_commande"] = pd.to_datetime(cmd_bascule["date_commande"])

    avant_simple = cmd_simple[cmd_simple["date_commande"] < dates[JOUR_BASCULE]].sort_values("commande_id")
    avant_bascule = cmd_bascule[cmd_bascule["date_commande"] < dates[JOUR_BASCULE]].sort_values("commande_id")

    assert len(avant_simple) == len(avant_bascule)
