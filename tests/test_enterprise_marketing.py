"""
tests/test_enterprise_marketing.py

Test de l'ajout Campagne/Marketing à enterprise_generator/ -- catégorie F,
hors périmètre de 03_Business_Scenario_Rules_v3_Session3.md, ajoutée pour
débloquer Causal AI (MMM a besoin d'une dépense par canal). Réutilise
synthetic/marketing.py et synthetic/entities.py::generate_dim_campagne
SANS MODIFICATION -- ces tests vérifient l'intégration, pas le mécanisme
Hill/Adstock lui-même (déjà testé dans tests/test_synthetic.py côté
source).

Lancer avec : pytest tests/test_enterprise_marketing.py -v
"""
import numpy as np
import pandas as pd
import pytest

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate


@pytest.fixture(scope="module")
def ds():
    profile = EnterpriseProfile(type_entreprise="retail", scenario="realiste", horizon_simulation_jours=250, seed=11)
    return generate(profile)


def test_campagnes_couvrent_tout_horizon_sans_trou_par_canal(ds):
    """Chaque canal doit avoir une campagne active à chaque jour de
    l'horizon -- sinon la dépense marketing de ce jour n'a nulle part
    où s'attribuer pour ce canal (contrat déjà garanti par
    synthetic/entities.py::generate_dim_campagne, vérifié ici dans le
    contexte entreprise)."""
    for canal_id, groupe in ds.campagnes.groupby("canal_id"):
        g = groupe.sort_values("date_debut")
        for i in range(len(g) - 1):
            fin_actuelle = g.iloc[i]["date_fin"]
            debut_suivant = g.iloc[i + 1]["date_debut"]
            assert debut_suivant == fin_actuelle + pd.Timedelta(days=1), (
                f"trou ou chevauchement entre campagnes du canal {canal_id}"
            )


def test_marketing_une_ligne_par_jour_et_par_canal(ds):
    n_jours = ds.ground_truth["dates"].shape[0]
    n_canaux = ds.canaux.shape[0]
    assert ds.marketing.shape[0] == n_jours * n_canaux


def test_marketing_depense_toujours_positive(ds):
    assert (ds.marketing["depense"] > 0).all()


def test_marketing_canal_id_reference_dim_canal(ds):
    assert ds.marketing["canal_id"].isin(ds.canaux["canal_id"]).all()


def test_campagnes_canal_id_reference_dim_canal(ds):
    assert ds.campagnes["canal_id"].isin(ds.canaux["canal_id"]).all()


def test_budget_journalier_moyen_coherent_avec_le_profil():
    """La dépense totale simulée doit être dans un ordre de grandeur
    plausible par rapport à budget_marketing_pct_ca -- pas une
    vérification exacte (le bruit + Adstock font varier le total), mais
    un garde-fou contre une inversion d'unité ou un facteur oublié."""
    profile = EnterpriseProfile(
        type_entreprise="retail", scenario="realiste", horizon_simulation_jours=300,
        seed=3, budget_marketing_pct_ca=0.08, ca_mensuel_base=250_000.0,
    )
    ds = generate(profile)
    depense_totale = ds.marketing["depense"].sum()
    n_mois = 300 / 30.0
    budget_attendu = profile.ca_mensuel_base * profile.budget_marketing_pct_ca * n_mois
    assert 0.5 * budget_attendu <= depense_totale <= 1.5 * budget_attendu


def test_macro_toujours_absent_apres_ajout_marketing():
    """Régression : l'ajout de marketing ne doit PAS introduire de
    câblage macro incident (point 3 du brief, toujours valable)."""
    import inspect
    from enterprise_generator import marketing as marketing_module

    source = inspect.getsource(marketing_module)
    assert "macro" not in source.lower() or "hors périmètre" in source.lower() or "hors perimetre" in source.lower()


def test_reproductibilite_campagnes_et_marketing():
    profile = EnterpriseProfile(type_entreprise="retail", scenario="realiste", horizon_simulation_jours=150, seed=99)
    ds1 = generate(profile)
    ds2 = generate(profile)
    assert ds1.campagnes["campagne_id"].equals(ds2.campagnes["campagne_id"])
    assert ds1.marketing["depense"].equals(ds2.marketing["depense"])


def test_lift_marketing_ne_produit_pas_de_commandes_negatives_ou_nan(ds):
    """Vérification indirecte : le lift marketing multiplie ca_signal,
    qui pilote l'intensité de Poisson -- s'assurer que la chaîne complète
    reste saine (pas de NaN/négatif propagé jusqu'aux commandes)."""
    assert ds.commandes.shape[0] > 0
    assert not ds.commandes["montant_total_contractuel"].isna().any()
    assert (ds.commandes["montant_total_contractuel"] >= 0).all()
