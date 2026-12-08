"""Tests unitaires de simulation.stream_simulator.

Couvre :
1. __init__ : dataset vide → ValueError ; dataset OK → dates / jour_courant=-1
2. tronquer_a : bornes, anti-fuite (aucune transaction post cutoff),
                cohérence FK (chaque ligne_commande a sa commande parente),
                tables statiques intégralement préservées
3. tick() : avance d'1j, insert count par table cohérent,
            StopIteration en fin de calendrier, reset puis tick repart de 0
4. Intégration bout-en-bout : tick jusqu'au jour N, tronquer_a(N-1) +
   tick(N-1) aboutissent au MEME dataset COMMITÉ (en base) vs TRONQUÉ (en mémoire).

Pour les tests nécessitant Postgres : décorateur @requires_postgres
(skippé automatiquement si le serveur n'est pas joignable).
"""
from __future__ import annotations

import copy

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from enterprise_generator.config import EnterpriseProfile
from enterprise_generator.engine import generate
from enterprise_generator.persist import truncate_enterprise_schema
from simulation.stream_simulator import StreamSimulator

try:
    from tests.conftest import PG_URL_DEFAULT, requires_postgres
except ImportError:
    PG_URL_DEFAULT = "postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test"
    import pytest as _pt
    def _pg_available():
        try:
            e = create_engine(PG_URL_DEFAULT, connect_args={"connect_timeout": 2})
            with e.connect() as c:
                return c.execute(text("SELECT 1")).scalar() == 1
        except Exception:
            return False
    requires_postgres = _pt.mark.skipif(not _pg_available(), reason="PostgreSQL unavailable")


# ── Fixture : EnterpriseDataset petit, rapide, déterministe ──────────────


@pytest.fixture(scope="module")
def small_ds():
    profile = EnterpriseProfile(
        type_entreprise="retail",
        scenario="realiste",
        horizon_simulation_jours=90,
        nb_produits=6,
        nb_services=1,
        nb_canaux=2,
        nb_filiales=2,
        ca_mensuel_base=60000.0,
        seed=2026,
    )
    return generate(profile)


# ═══════════════════════════ #1. Constructeur ═══════════════════════════


def test_init_dataset_vide_raise(small_ds):
    ds_bad = copy.deepcopy(small_ds)
    gt_cassé = dict(ds_bad.ground_truth)
    gt_cassé["dates"] = pd.DatetimeIndex([])
    ds_bad.ground_truth = gt_cassé
    dummy_engine = None
    with pytest.raises(ValueError, match="ground_truth\['dates'\] est vide"):
        StreamSimulator(dataset_complet=ds_bad, engine_postgres=dummy_engine)


def test_init_etat_initial(small_ds):
    sim = StreamSimulator(small_ds, engine_postgres=None)
    assert sim.n_dates == 90
    assert sim.jour_courant == -1
    assert len(sim.dates) == 90
    assert sim.dates.is_monotonic_increasing


# ═══════════════════════════ #2. tronquer_a ════════════════════════════


def test_tronquer_bornes_raise(small_ds):
    sim = StreamSimulator(small_ds, engine_postgres=None)
    with pytest.raises(IndexError):
        sim.tronquer_a(-1)
    with pytest.raises(IndexError):
        sim.tronquer_a(9999)


def test_tronquer_pas_de_fuite_futur(small_ds):
    sim = StreamSimulator(small_ds, engine_postgres=None)
    as_of = 42
    cutoff = pd.Timestamp(sim.dates[as_of]).normalize()

    tr = sim.tronquer_a(as_of)

    # Aucune commande ne doit être datée APRES cutoff
    dates_cmd = pd.to_datetime(tr.commandes["date_commande"])
    assert dates_cmd.max() <= cutoff, "Fuite temporelle sur commandes"

    dates_fac = pd.to_datetime(tr.factures["date_facture"])
    if len(dates_fac):
        assert dates_fac.max() <= cutoff, "Fuite sur factures"

    dates_pay = pd.to_datetime(tr.paiements["date_echeance"])
    if len(dates_pay):
        assert dates_pay.max() <= cutoff, "Fuite sur paiements"

    # Client avec date_acquisition > cutoff : pas présent
    cli_dates = pd.to_datetime(tr.clients["date_acquisition"])
    if len(cli_dates):
        assert cli_dates.max() <= cutoff, "Fuite sur clients"


def test_tronquer_tables_statiques_inchangees(small_ds):
    sim = StreamSimulator(small_ds, engine_postgres=None)
    tr = sim.tronquer_a(30)
    # Produits/services/canaux : référentiels intègres
    assert len(tr.produits) == len(small_ds.produits)
    assert len(tr.services) == len(small_ds.services)
    assert len(tr.canaux) == len(small_ds.canaux)
    assert len(tr.entreprise) == 1
    assert len(tr.filiales) == len(small_ds.filiales)


def test_tronquer_coherence_fk_lignes_commande_parent_presente(small_ds):
    """Chaque ligne_commande présente doit avoir sa commande parente
    présente aussi (pas de "ligne orpheline")."""
    sim = StreamSimulator(small_ds, engine_postgres=None)
    tr = sim.tronquer_a(60)
    cmd_ids = set(tr.commandes["commande_id"])
    lc_ids = set(tr.lignes_commande["commande_id"])
    assert lc_ids.issubset(cmd_ids), "Lignes de commande orphelines dans tronquer_a"


def test_tronquer_monotonie_croissante(small_ds):
    """tronquer_a(j) est monotone : j2 > j1 => toutes les lignes de j1 sont présentes dans j2."""
    sim = StreamSimulator(small_ds, engine_postgres=None)
    tr1 = sim.tronquer_a(30)
    tr2 = sim.tronquer_a(60)
    assert len(tr2.commandes) >= len(tr1.commandes)
    assert len(tr2.factures) >= len(tr1.factures)
    assert len(tr2.clients) >= len(tr1.clients)
    # Contrainte forte : commandes de tr1 ⊆ commandes de tr2
    assert set(tr1.commandes["commande_id"]).issubset(set(tr2.commandes["commande_id"]))


# ═══════════════════════════ #3. tick / reset (Postgres) ════════════════


@pytest.fixture(scope="module")
def engine_pg():
    """Engine dédié aux tests Postgres (module-scoped pour réutiliser 1 connexion)."""
    e = create_engine(PG_URL_DEFAULT, future=True, pool_pre_ping=True)
    truncate_enterprise_schema(e)
    yield e
    truncate_enterprise_schema(e)
    e.dispose()


@requires_postgres
def test_tick_premier_jour_insere_dimensions(small_ds, engine_pg):
    sim = StreamSimulator(small_ds, engine_postgres=engine_pg)
    sim.reset()
    rapport = sim.tick()
    assert rapport["jour_index"] == 0
    assert sim.jour_courant == 0
    # Jour 0 = dimensions + dim_date + 1er lot transactions
    with engine_pg.connect() as conn:
        n_prod = conn.execute(text("SELECT COUNT(*) FROM clean.dim_produit")).scalar()
        n_date = conn.execute(text("SELECT COUNT(*) FROM clean.dim_date")).scalar()
    assert n_prod == len(small_ds.produits)
    assert n_date == 1


@requires_postgres
def test_tick_plusieurs_jours_cumule_lignes(small_ds, engine_pg):
    sim = StreamSimulator(small_ds, engine_postgres=engine_pg)
    sim.reset()
    totals = []
    for _ in range(10):
        rap = sim.tick()
        totals.append(rap["total_insere"])
    # Les 10 ticks ont inséré du contenu (le premier est le plus gros : dimensions)
    assert sum(totals) >= len(small_ds.produits)
    assert sim.jour_courant == 9


@requires_postgres
def test_tick_fin_stopiteration(small_ds, engine_pg):
    sim = StreamSimulator(small_ds, engine_postgres=engine_pg)
    sim.reset()
    for _ in range(sim.n_dates):
        sim.tick()
    with pytest.raises(StopIteration):
        sim.tick()


@requires_postgres
def test_reset_remet_a_zero(small_ds, engine_pg):
    sim = StreamSimulator(small_ds, engine_postgres=engine_pg)
    sim.reset()
    for _ in range(5):
        sim.tick()
    assert sim.jour_courant == 4
    sim.reset()
    assert sim.jour_courant == -1
    with engine_pg.connect() as conn:
        n_cmd = conn.execute(text("SELECT COUNT(*) FROM clean.commande")).scalar()
    assert n_cmd == 0


@requires_postgres
def test_equivalence_tick_cumule_vs_tronquer_a(small_ds, engine_pg):
    """PROPITÉTÉ CLÉ DE COHÉRENCE : après N ticks successifs, le dataset
    tronqué à N-1 (mémoire) DOIT avoir EXACTEMENT les mêmes commandes
    que ce qui est COMMITTÉ dans Postgres. Garantit que tick() et
    tronquer_a() appliquent rigoureusement la même règle de filtrage."""
    N = 55
    sim = StreamSimulator(small_ds, engine_postgres=engine_pg)
    sim.reset()
    for _ in range(N):
        sim.tick()
    # Dataset tronqué en mémoire
    tr = sim.tronquer_a(N - 1)
    cmd_mem = sorted(tr.commandes["commande_id"].astype(str).tolist())
    with engine_pg.connect() as conn:
        rows = conn.execute(text("SELECT commande_id FROM clean.commande ORDER BY commande_id")).fetchall()
        cmd_pg = sorted(str(r[0]) for r in rows)
    assert cmd_mem == cmd_pg, (
        "Incohérence tronquer_a vs ticks : les commandes en mémoire "
        "ne correspondent pas aux commandes persistées en Postgres."
    )
    # Même vérification sur les paiements
    pay_mem = sorted(tr.paiements["paiement_id"].astype(str).tolist())
    with engine_pg.connect() as conn:
        rows = conn.execute(text("SELECT paiement_id FROM clean.paiement ORDER BY paiement_id")).fetchall()
        pay_pg = sorted(str(r[0]) for r in rows)
    assert pay_mem == pay_pg, "Incohérence paiements tronquer_a ↔ Postgres"
