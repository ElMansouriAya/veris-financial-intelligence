"""Create raw landing tables, raw.batches control table, and clean.* schema
(dims/facts/ext signals) -- CDC 7.2, 7.3, 7.4.

Design notes:
- raw.* tables mirror clean shape + batch metadata (source, batch_id,
  ingested_at) so Great Expectations validates real typed columns, not
  untyped JSON blobs. This is a deliberate deviation from "raw = totally
  unmodified" in the strictest sense -- we DO type-cast on the way into
  raw, because an ingestion-time GE suite needs concrete types to check
  against. What raw genuinely preserves is ROW CONTENT (nothing is
  cleaned/deduplicated/joined yet) and full lineage (batch_id, source).
- clean.dim_produit uses a surrogate key + SCD Type 2 (valide_depuis/
  valide_jusqu_a/est_courant) because product price changes affect
  historical margin calculations -- CDC doesn't mandate this table-by-
  table, but this is the one dimension where losing history would
  silently corrupt a downstream metric. Because SCD2 means produit_id is
  NOT unique in this table, fait_* tables reference produit_id as a plain
  column (integrity checked at the application layer in dag_nettoyage's
  referential-integrity task, not a DB-level FK) -- a real FK constraint
  can't target a non-unique column.
- dim_canal / dim_client / dim_campagne are SCD Type 1 (overwrite) and
  DO get real DB-level FK constraints from fait_* tables, since their
  natural key stays unique.

Revision ID: d04e28a70a7e
Revises: None
Create Date: 2026-07-04
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "d04e28a70a7e"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── raw.batches: control table, one row per ingestion attempt ───────
    op.create_table(
        "batches",
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("table_name", sa.Text, nullable=False),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("profile_name", sa.Text, nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("statut", sa.Text, nullable=False, server_default="PENDING"),  # PENDING|VALID|QUARANTINED
        sa.Column("n_rows", sa.Integer, nullable=True),
        sa.Column("ge_report", postgresql.JSONB, nullable=True),
        schema="raw",
    )

    # ── raw landing tables (typed + batch metadata) ──────────────────────
    def _raw_meta_cols():
        return [
            sa.Column("_batch_id", postgresql.UUID(as_uuid=True),
                       sa.ForeignKey("raw.batches.batch_id"), nullable=False),
            sa.Column("_source", sa.Text, nullable=False),
            sa.Column("_ingested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
            sa.Column("_row_hash", sa.Text, nullable=False),  # dedup key
        ]

    op.create_table(
        "dim_produit", sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nom", sa.Text), sa.Column("categorie", sa.Text), sa.Column("sous_categorie", sa.Text),
        sa.Column("prix_unitaire", sa.Numeric), sa.Column("cout_unitaire", sa.Numeric),
        sa.Column("date_lancement", sa.Date, nullable=True), sa.Column("actif", sa.Boolean),
        *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "dim_canal", sa.Column("canal_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nom", sa.Text), sa.Column("type", sa.Text), sa.Column("plateforme", sa.Text),
        *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "dim_client", sa.Column("client_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("segment", sa.Text), sa.Column("canal_acquisition", postgresql.UUID(as_uuid=True)),
        sa.Column("date_acquisition", sa.Date), sa.Column("region", sa.Text), sa.Column("cohorte_mois", sa.Text),
        *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "dim_campagne", sa.Column("campagne_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True)), sa.Column("date_debut", sa.Date),
        sa.Column("date_fin", sa.Date), sa.Column("budget", sa.Numeric), sa.Column("objectif", sa.Text),
        sa.Column("statut", sa.Text), *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "fait_ca", sa.Column("date", sa.Date), sa.Column("produit_id", postgresql.UUID(as_uuid=True)),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True)), sa.Column("segment_client", sa.Text),
        sa.Column("ca_brut", sa.Numeric), sa.Column("unites", sa.Numeric), sa.Column("retours", sa.Numeric),
        sa.Column("ca_net", sa.Numeric), *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "fait_commandes", sa.Column("commande_id", postgresql.UUID(as_uuid=True)), sa.Column("date", sa.Date),
        sa.Column("client_id", postgresql.UUID(as_uuid=True)), sa.Column("produit_id", postgresql.UUID(as_uuid=True)),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True)), sa.Column("montant", sa.Numeric),
        sa.Column("statut", sa.Text), sa.Column("delai_livraison_j", sa.Integer),
        *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "fait_marketing", sa.Column("date", sa.Date), sa.Column("campagne_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True)), sa.Column("depense", sa.Numeric),
        sa.Column("impressions", sa.Numeric), sa.Column("clics", sa.Numeric), sa.Column("leads", sa.Numeric),
        sa.Column("conversions", sa.Numeric), *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "fait_couts", sa.Column("date", sa.Date), sa.Column("type_cout", sa.Text), sa.Column("montant", sa.Numeric),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=True), sa.Column("departement", sa.Text),
        *_raw_meta_cols(), schema="raw",
    )
    op.create_table(
        "fait_evt_client", sa.Column("client_id", postgresql.UUID(as_uuid=True)), sa.Column("date", sa.Date),
        sa.Column("type_evt", sa.Text), sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=True),
        *_raw_meta_cols(), schema="raw",
    )

    # ── clean.* dimensions ────────────────────────────────────────────────
    op.create_table(
        "dim_produit",
        sa.Column("sk", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nom", sa.Text), sa.Column("categorie", sa.Text), sa.Column("sous_categorie", sa.Text),
        sa.Column("prix_unitaire", sa.Numeric, nullable=False), sa.Column("cout_unitaire", sa.Numeric, nullable=False),
        sa.Column("date_lancement", sa.Date, nullable=True), sa.Column("actif", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("valide_depuis", sa.Date, nullable=False),
        sa.Column("valide_jusqu_a", sa.Date, nullable=True),
        sa.Column("est_courant", sa.Boolean, nullable=False, server_default=sa.true()),
        schema="clean",
    )
    op.create_index("ix_clean_dim_produit_courant", "dim_produit", ["produit_id", "est_courant"], schema="clean")

    op.create_table(
        "dim_canal", sa.Column("canal_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("nom", sa.Text, nullable=False), sa.Column("type", sa.Text, nullable=False),
        sa.Column("plateforme", sa.Text), schema="clean",
    )
    op.create_table(
        "dim_client", sa.Column("client_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("segment", sa.Text, nullable=False),
        sa.Column("canal_acquisition", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_canal.canal_id")),
        sa.Column("date_acquisition", sa.Date, nullable=False), sa.Column("region", sa.Text),
        sa.Column("cohorte_mois", sa.Text), schema="clean",
    )
    op.create_table(
        "dim_campagne", sa.Column("campagne_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_canal.canal_id"), nullable=False),
        sa.Column("date_debut", sa.Date, nullable=False), sa.Column("date_fin", sa.Date, nullable=False),
        sa.Column("budget", sa.Numeric), sa.Column("objectif", sa.Text), sa.Column("statut", sa.Text),
        schema="clean",
    )
    op.create_table(
        "dim_date", sa.Column("date_id", sa.Date, primary_key=True), sa.Column("jour_semaine", sa.Integer),
        sa.Column("mois", sa.Integer), sa.Column("trimestre", sa.Integer), sa.Column("is_jour_ferie", sa.Boolean),
        sa.Column("semaine_fiscale", sa.Integer), sa.Column("annee_fiscale", sa.Integer), schema="clean",
    )

    # ── clean.* facts (produit_id NOT a DB FK -- see module docstring) ───
    op.create_table(
        "fait_ca", sa.Column("date", sa.Date, sa.ForeignKey("clean.dim_date.date_id"), nullable=False),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_canal.canal_id"), nullable=False),
        sa.Column("segment_client", sa.Text, nullable=False), sa.Column("ca_brut", sa.Numeric, nullable=False),
        sa.Column("unites", sa.Numeric), sa.Column("retours", sa.Numeric), sa.Column("ca_net", sa.Numeric),
        schema="clean",
    )
    op.create_table(
        "fait_commandes", sa.Column("commande_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("date", sa.Date, sa.ForeignKey("clean.dim_date.date_id"), nullable=False),
        sa.Column("client_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_client.client_id"), nullable=False),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_canal.canal_id"), nullable=False),
        sa.Column("montant", sa.Numeric, nullable=False), sa.Column("statut", sa.Text),
        sa.Column("delai_livraison_j", sa.Integer), schema="clean",
    )
    op.create_table(
        "fait_marketing", sa.Column("date", sa.Date, sa.ForeignKey("clean.dim_date.date_id"), nullable=False),
        sa.Column("campagne_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_campagne.campagne_id"), nullable=True),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_canal.canal_id"), nullable=False),
        sa.Column("depense", sa.Numeric), sa.Column("impressions", sa.Numeric), sa.Column("clics", sa.Numeric),
        sa.Column("leads", sa.Numeric), sa.Column("conversions", sa.Numeric), schema="clean",
    )
    op.create_table(
        "fait_couts", sa.Column("date", sa.Date, sa.ForeignKey("clean.dim_date.date_id"), nullable=False),
        sa.Column("type_cout", sa.Text, nullable=False), sa.Column("montant", sa.Numeric, nullable=False),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=True), sa.Column("departement", sa.Text),
        schema="clean",
    )
    op.create_table(
        "fait_evt_client", sa.Column("client_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("clean.dim_client.client_id"), nullable=False),
        sa.Column("date", sa.Date, sa.ForeignKey("clean.dim_date.date_id"), nullable=False),
        sa.Column("type_evt", sa.Text, nullable=False), sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=True),
        schema="clean",
    )

    # ── clean.* external signal tables ───────────────────────────────────
    op.create_table(
        "ext_macro", sa.Column("date", sa.Date, nullable=False), sa.Column("nom_indicateur", sa.Text, nullable=False),
        sa.Column("valeur", sa.Numeric, nullable=False), sa.Column("source", sa.Text, nullable=False),
        schema="clean",
    )
    op.create_primary_key("pk_ext_macro", "ext_macro", ["date", "nom_indicateur"], schema="clean")

    op.create_table(
        "ext_sentiment", sa.Column("date", sa.Date, nullable=False), sa.Column("mot_cle", sa.Text, nullable=False),
        sa.Column("score_sentiment", sa.Numeric, nullable=False), sa.Column("nb_articles", sa.Integer),
        sa.Column("source", sa.Text, nullable=False), schema="clean",
    )
    op.create_primary_key("pk_ext_sentiment", "ext_sentiment", ["date", "mot_cle"], schema="clean")

    op.create_table(
        "ext_tendances", sa.Column("date", sa.Date, nullable=False), sa.Column("mot_cle", sa.Text, nullable=False),
        sa.Column("indice_interet", sa.Numeric, nullable=False), sa.Column("source", sa.Text, nullable=False),
        schema="clean",
    )
    op.create_primary_key("pk_ext_tendances", "ext_tendances", ["date", "mot_cle"], schema="clean")

    # ── quality alert table (structured logs + DB, Prometheus deferred) ──
    op.create_table(
        "alertes_qualite",
        sa.Column("alerte_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("batch_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("raw.batches.batch_id"), nullable=True),
        sa.Column("severite", sa.Text, nullable=False),  # INFO|WARNING|CRITICAL
        sa.Column("message", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("resolue", sa.Boolean, nullable=False, server_default=sa.false()),
        schema="raw",
    )


def downgrade() -> None:
    for table in ["alertes_qualite"]:
        op.drop_table(table, schema="raw")
    for table in ["ext_tendances", "ext_sentiment", "ext_macro", "fait_evt_client", "fait_couts",
                  "fait_marketing", "fait_commandes", "fait_ca", "dim_date", "dim_campagne", "dim_client",
                  "dim_canal", "dim_produit"]:
        op.drop_table(table, schema="clean")
    for table in ["fait_evt_client", "fait_couts", "fait_marketing", "fait_commandes", "fait_ca",
                  "dim_campagne", "dim_client", "dim_canal", "dim_produit"]:
        op.drop_table(table, schema="raw")
    op.drop_table("batches", schema="raw")
