"""
Persistance de EnterpriseDataset vers Postgres (schema clean.*).

Ordre d'insertion : respecte les contraintes de clé etrangere (parents
avant enfants) -- dim_date en premier (fait_marketing en depend via FK),
puis entreprise -> filiales -> produits/services/canaux -> campagnes ->
clients -> commandes -> lignes_commande -> factures -> paiements ->
incidents_livraison/sav/retours/avoirs -> marketing.

ECARTS ASSUMES, documentes ici (pas silencieux) :
- clean.fait_marketing a des colonnes que le generateur ne produit pas
  (campagne_id, impressions, clics, leads, conversions) -- le generateur
  simule la depense par canal (Hill+Adstock) mais pas un entonnoir
  marketing complet (impressions -> clics -> leads -> conversions), et
  la depense n'est pas actuellement rattachee a une campagne_id precise
  (agregee par canal+jour). Ces colonnes sont inserees a NULL,
  explicitement, pas omises silencieusement.
- clean.dim_date.is_jour_ferie est toujours False (pas de calendrier de
  jours feries branche) -- simplification assumee, pas un oubli.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from enterprise_generator.engine import EnterpriseDataset


def _populate_dim_date(engine: Engine, dates: pd.DatetimeIndex) -> None:
    df = pd.DataFrame({"date_id": pd.to_datetime(dates).date})
    dt = pd.to_datetime(df["date_id"])
    df["jour_semaine"] = dt.dt.dayofweek + 1  # 1=lundi, coherent avec le reste du projet
    df["mois"] = dt.dt.month
    df["trimestre"] = dt.dt.quarter
    df["is_jour_ferie"] = False  # simplification assumee, voir docstring du module
    df["semaine_fiscale"] = dt.dt.isocalendar().week.astype(int)
    df["annee_fiscale"] = dt.dt.year

    with engine.begin() as conn:
        df.to_sql("dim_date", conn, schema="clean", if_exists="append", index=False,
                   method="multi", chunksize=500)


def _insert_df(engine: Engine, df: pd.DataFrame, table: str, extra_cols: dict | None = None) -> None:
    if df.empty:
        return
    df = df.copy()
    if extra_cols:
        for col, value in extra_cols.items():
            if col not in df.columns:
                df[col] = value
    with engine.begin() as conn:
        df.to_sql(table, conn, schema="clean", if_exists="append", index=False,
                   method="multi", chunksize=500)


def persist_dataset(engine: Engine, ds: EnterpriseDataset) -> None:
    """Ecrit l'integralite du dataset genere dans clean.* -- ordre figé
    pour respecter les FK. N'efface rien avant insertion (voir
    truncate_enterprise_schema pour repartir de zero)."""
    _populate_dim_date(engine, ds.ground_truth["dates"])

    _insert_df(engine, ds.entreprise, "entreprise")
    _insert_df(engine, ds.filiales, "filiale")
    _insert_df(engine, ds.produits, "dim_produit")
    _insert_df(engine, ds.services, "service")
    _insert_df(engine, ds.canaux, "dim_canal")
    _insert_df(engine, ds.campagnes, "dim_campagne")
    _insert_df(engine, ds.clients, "dim_client")
    _insert_df(engine, ds.commandes, "commande")
    _insert_df(engine, ds.lignes_commande, "ligne_commande")
    _insert_df(engine, ds.factures, "facture")
    _insert_df(engine, ds.paiements, "paiement")
    _insert_df(engine, ds.incidents_livraison, "incident_livraison")
    _insert_df(engine, ds.sav, "sav")
    _insert_df(engine, ds.avoirs, "avoir")
    _insert_df(engine, ds.retours, "retour")
    # campagne_id/impressions/clics/leads/conversions absents du generateur
    # -- voir docstring du module, insere explicitement a NULL.
    _insert_df(engine, ds.marketing, "fait_marketing",
               extra_cols={"campagne_id": None, "impressions": None, "clics": None,
                           "leads": None, "conversions": None})


def truncate_enterprise_schema(engine: Engine) -> None:
    """Vide toutes les tables clean.* du schema Entreprise, dans l'ordre
    inverse de persist_dataset (enfants avant parents) -- pour repartir
    d'une base propre entre deux generations, en developpement/test.

    Cree les schemas raw/clean/features/serving/audit si absents
    (idempotent, pratique pour des bases fraichement recrees sans passer
    par alembic au prealable). Ignore silencieusement les tables qui
    n'existent pas encore (TRUNCATE n'accepte pas IF EXISTS en PostgreSQL).
    """
    with engine.begin() as conn:
        for s in ("raw", "clean", "features", "serving", "audit"):
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {s}"))
    tables_in_reverse_order = [
        "fait_marketing", "retour", "avoir", "sav", "incident_livraison",
        "paiement", "facture", "ligne_commande", "commande", "dim_client",
        "dim_campagne", "dim_canal", "service", "dim_produit", "filiale",
        "entreprise", "dim_date",
    ]
    with engine.begin() as conn:
        existing = {
            r[0] for r in conn.execute(text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'clean' AND table_type = 'BASE TABLE'"
            )).fetchall()
        }
        for table in tables_in_reverse_order:
            if table in existing:
                conn.execute(text(f"TRUNCATE TABLE clean.{table} CASCADE"))
