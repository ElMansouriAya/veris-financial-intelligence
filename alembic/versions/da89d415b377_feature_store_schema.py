"""Feature Store (CDC 7.5): features.ts_features_ca (materialized daily
features, grain = date+produit+canal per CDC's own wording) and
features.registre_features (a catalog of what each feature IS -- name,
version, computation logic, which consumer relies on it -- separate from
the values themselves, so documentation can't silently drift from
implementation: registry.py upserts this table FROM the same feature
definitions the engine actually runs).

label_regime / probabilite_etat_stress are nullable and populated later
by Phase 6 -- see the chat discussion: computing them now would require
either leaking Phase 2's ground-truth regime (defeating the purpose of
keeping it walled off) or building a throwaway HMM that gets replaced,
neither of which is worth doing prematurely.

Revision ID: da89d415b377
Revises: cab26244c32b
Create Date: 2026-07-05
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "da89d415b377"
down_revision = "cab26244c32b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ts_features_ca",
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("produit_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True), nullable=False),

        # Lag features
        *[sa.Column(f"ca_lag_{n}", sa.Numeric) for n in (7, 14, 21, 28, 60, 90)],

        # Rolling statistics
        sa.Column("ca_moy_7", sa.Numeric), sa.Column("ca_moy_14", sa.Numeric),
        sa.Column("ca_moy_28", sa.Numeric), sa.Column("ca_moy_90", sa.Numeric),
        sa.Column("ca_std_28", sa.Numeric),
        sa.Column("ca_min_28", sa.Numeric), sa.Column("ca_max_28", sa.Numeric),

        # Momentum
        sa.Column("ca_variation_7j", sa.Numeric), sa.Column("ca_variation_28j", sa.Numeric),
        sa.Column("ca_acceleration", sa.Numeric),

        # Marketing (adstock-derived, per canal -- already canal-scoped via the table grain)
        sa.Column("depense_adstock_7j", sa.Numeric), sa.Column("taux_conversion_lag_7", sa.Numeric),

        # Fourier (weekly + monthly cycles, 3 harmonics each)
        *[sa.Column(f"fourier_{cycle}_{fn}_{k}", sa.Numeric)
          for cycle in ("hebdo", "mensuel") for fn in ("sin", "cos") for k in (1, 2, 3)],

        # Macro (generic over whatever clean.ext_macro indicators exist)
        sa.Column("variation_ipc", sa.Numeric, nullable=True),
        sa.Column("pmi", sa.Numeric, nullable=True),
        sa.Column("confiance_consommateur_lag30", sa.Numeric, nullable=True),

        # Sentiment
        sa.Column("score_sentiment_3j_moy", sa.Numeric, nullable=True),
        sa.Column("tendance_sentiment_7j", sa.Numeric, nullable=True),

        # Regime -- reserved, populated by Phase 6 (see module docstring)
        sa.Column("label_regime", sa.Integer, nullable=True),
        sa.Column("probabilite_etat_stress", sa.Numeric, nullable=True),

        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="features",
    )
    op.create_primary_key("pk_ts_features_ca", "ts_features_ca", ["date", "produit_id", "canal_id"], schema="features")

    op.create_table(
        "registre_features",
        sa.Column("nom", sa.Text, primary_key=True),
        sa.Column("version", sa.Text, nullable=False),
        sa.Column("logique_calcul", sa.Text, nullable=False),
        sa.Column("date_maj", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("utilise_par", postgresql.ARRAY(sa.Text), nullable=False),  # forecasting|risk|agents
        schema="features",
    )


def downgrade() -> None:
    op.drop_table("registre_features", schema="features")
    op.drop_table("ts_features_ca", schema="features")
