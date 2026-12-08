"""
Phase 5 schema additions.

features.ts_features_total: the 'aggregation bridge' between Phase 4's
per-(produit,canal) Feature Store and Phase 5's forecasting target.
CDC's own model-selection table (5.3) says forecasting targets '1 serie
principale' (one main series) -- serving.previsions has no produit_id/
canal_id columns at all -- so the forecasting engine needs lag/rolling/
momentum features computed on the TOTAL daily CA series, not summed from
the per-(produit,canal) features (summing non-linear stats like rolling
std or a ratio-based momentum feature across combos does not equal the
same stat computed on the aggregate -- only linear operations like lags
commute with summation). This table stores that dedicated aggregate
feature set, computed by forecasting/aggregate_features.py reusing the
SAME lag/rolling/momentum/fourier primitives from features/*.py.

serving.previsions: exact shape from CDC 7.6 (run_id, date_gen,
date_cible, modele, p10/p25/p50/p75/p90, couverture_conforme).

Revision ID: 415bb1a58d77
Revises: da89d415b377
Create Date: 2026-07-05
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "415bb1a58d77"
down_revision = "da89d415b377"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ts_features_total",
        sa.Column("date", sa.Date, primary_key=True),
        *[sa.Column(f"ca_lag_{n}", sa.Numeric) for n in (7, 14, 21, 28, 60, 90)],
        sa.Column("ca_moy_7", sa.Numeric), sa.Column("ca_moy_14", sa.Numeric),
        sa.Column("ca_moy_28", sa.Numeric), sa.Column("ca_moy_90", sa.Numeric),
        sa.Column("ca_std_28", sa.Numeric),
        sa.Column("ca_min_28", sa.Numeric), sa.Column("ca_max_28", sa.Numeric),
        sa.Column("ca_variation_7j", sa.Numeric), sa.Column("ca_variation_28j", sa.Numeric),
        sa.Column("ca_acceleration", sa.Numeric),
        sa.Column("depense_adstock_7j_total", sa.Numeric),
        sa.Column("taux_conversion_lag_7_total", sa.Numeric),
        *[sa.Column(f"fourier_{cycle}_{fn}_{k}", sa.Numeric)
          for cycle in ("hebdo", "mensuel") for fn in ("sin", "cos") for k in (1, 2, 3)],
        sa.Column("variation_ipc", sa.Numeric, nullable=True),
        sa.Column("pmi", sa.Numeric, nullable=True),
        sa.Column("confiance_consommateur_lag30", sa.Numeric, nullable=True),
        sa.Column("score_sentiment_3j_moy", sa.Numeric, nullable=True),
        sa.Column("tendance_sentiment_7j", sa.Numeric, nullable=True),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="features",
    )

    op.create_table(
        "previsions",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("date_gen", sa.Date, nullable=False),   # the date the forecast was generated FROM
        sa.Column("date_cible", sa.Date, nullable=False),  # the date being forecast (date_gen + horizon)
        sa.Column("horizon_jours", sa.Integer, nullable=False),  # 30 | 60 | 90 -- not in CDC's literal column
        # list but required to disambiguate rows sharing the same
        # (run_id, date_cible) is not possible; kept explicit for clarity
        # and so a query for 'the 30-day forecast' doesn't need to compute
        # date_cible - date_gen every time.
        sa.Column("modele", sa.Text, nullable=False),
        sa.Column("p10", sa.Numeric, nullable=False), sa.Column("p25", sa.Numeric, nullable=False),
        sa.Column("p50", sa.Numeric, nullable=False), sa.Column("p75", sa.Numeric, nullable=False),
        sa.Column("p90", sa.Numeric, nullable=False),
        sa.Column("couverture_conforme", sa.Boolean, nullable=False),
        schema="serving",
    )
    op.create_primary_key("pk_previsions", "previsions", ["run_id", "date_cible"], schema="serving")


def downgrade() -> None:
    op.drop_table("previsions", schema="serving")
    op.drop_table("ts_features_total", schema="features")
