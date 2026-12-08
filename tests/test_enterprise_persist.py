"""
tests/test_enterprise_persist.py

Test de enterprise_generator/persist.py -- nécessite Postgres (voir
tests/conftest.py::requires_postgres). Vérifie non seulement que
l'insertion ne plante pas, mais que ce qui est relu depuis la base
donne des features IDENTIQUES à celles calculées en mémoire -- la
vraie preuve que la persistance ne perd et ne déforme rien, pas
seulement qu'elle "ne lève pas d'exception".

Lancer avec : pytest tests/test_enterprise_persist.py -v
"""
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_generator.persist import persist_dataset, truncate_enterprise_schema
from enterprise_features.base import FeatureInputs
from enterprise_features.build import build_all


@pytest.fixture
def pg_engine():
    engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test")
    truncate_enterprise_schema(engine)
    yield engine
    truncate_enterprise_schema(engine)


@pytest.fixture
def ds():
    profile = EnterpriseProfile(type_entreprise="retail", scenario="realiste", horizon_simulation_jours=120, seed=4)
    return generate(profile)


def test_persist_writes_every_table_with_correct_row_count(pg_engine, ds):
    persist_dataset(pg_engine, ds)
    expected = {
        "entreprise": len(ds.entreprise), "filiale": len(ds.filiales), "dim_produit": len(ds.produits),
        "service": len(ds.services), "dim_canal": len(ds.canaux), "dim_campagne": len(ds.campagnes),
        "dim_client": len(ds.clients), "commande": len(ds.commandes), "ligne_commande": len(ds.lignes_commande),
        "facture": len(ds.factures), "paiement": len(ds.paiements),
        "incident_livraison": len(ds.incidents_livraison), "sav": len(ds.sav),
        "avoir": len(ds.avoirs), "retour": len(ds.retours), "fait_marketing": len(ds.marketing),
    }
    with pg_engine.connect() as conn:
        for table, expected_count in expected.items():
            actual = conn.execute(text(f"SELECT count(*) FROM clean.{table}")).scalar()
            assert actual == expected_count, f"{table}: attendu {expected_count}, trouvé {actual}"


def test_dim_date_covers_full_simulation_horizon(pg_engine, ds):
    persist_dataset(pg_engine, ds)
    with pg_engine.connect() as conn:
        n_dates = conn.execute(text("SELECT count(*) FROM clean.dim_date")).scalar()
    assert n_dates == len(ds.ground_truth["dates"])


def test_features_from_postgres_match_features_from_memory_exactly(pg_engine, ds):
    """Le vrai test : pas seulement que l'insertion réussit, mais que ce
    qui est relu produit des résultats identiques à la source en
    mémoire -- preuve que rien n'est perdu ou déformé par le
    round-trip Postgres."""
    persist_dataset(pg_engine, ds)

    fs_memoire = build_all(FeatureInputs.from_dataset(ds))
    entreprise_id = ds.entreprise.iloc[0]["entreprise_id"]
    fs_postgres = build_all(FeatureInputs.from_postgres(pg_engine, entreprise_id=entreprise_id))

    assert fs_memoire.daily.shape == fs_postgres.daily.shape
    common_cols = [c for c in fs_memoire.daily.columns if c in fs_postgres.daily.columns]
    assert len(common_cols) == fs_memoire.daily.shape[1]

    for col in common_cols:
        a = fs_memoire.daily[col].reset_index(drop=True)
        b = fs_postgres.daily[col].reset_index(drop=True)
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            diff = (a.fillna(-999999) - pd.to_numeric(b, errors="coerce").fillna(-999999)).abs().max()
            assert diff < 0.01, f"colonne {col}: écart max {diff}"
        else:
            assert a.astype(str).equals(b.astype(str)), f"colonne {col} diverge"


def test_paiement_en_retard_has_real_payment_date():
    """Régression : la contrainte ck_paiement_statut_date_coherent a été
    corrigée pour accepter date_paiement_reel non nulle sur 'en_retard'
    (paiement honoré, mais tardif) -- vérifie que ce cas précis
    s'insère sans erreur de contrainte."""
    engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test")
    truncate_enterprise_schema(engine)
    try:
        profile = EnterpriseProfile(
            type_entreprise="retail", scenario="realiste", horizon_simulation_jours=120, seed=4,
        )
        local_ds = generate(profile)
        assert (local_ds.paiements["statut"] == "en_retard").any(), "le scenario doit produire au moins un paiement en_retard"
        persist_dataset(engine, local_ds)  # ne doit pas lever d'IntegrityError
    finally:
        truncate_enterprise_schema(engine)


def test_truncate_enterprise_schema_empties_everything(pg_engine, ds):
    persist_dataset(pg_engine, ds)
    truncate_enterprise_schema(pg_engine)
    with pg_engine.connect() as conn:
        for table in ["entreprise", "commande", "paiement", "dim_date"]:
            n = conn.execute(text(f"SELECT count(*) FROM clean.{table}")).scalar()
            assert n == 0, f"{table} devrait etre vide apres truncate"
