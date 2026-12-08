"""Risk Engine serving tables (CDC 7.6): serving.metriques_risque
(VaR/ES/drawdown/regime, one row per daily run) and serving.scenarios
(Monte Carlo path envelopes for the 4 predefined scenarios, JSONB paths
for the fan-chart dashboard).

label_regime here is the ACTUAL HMM-detected value -- this is where
Phase 4's reserved NULL columns in features.ts_features_total finally
get backfilled (via UPDATE, see risk/engine.py), now that an honestly-
fitted (not ground-truth-leaked) regime detector exists.

Revision ID: 81a47c5c0249
Revises: 415bb1a58d77
Create Date: 2026-07-06
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "81a47c5c0249"
down_revision = "415bb1a58d77"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "metriques_risque",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("var_95", sa.Numeric, nullable=False),
        sa.Column("var_99", sa.Numeric, nullable=False),
        sa.Column("es_95", sa.Numeric, nullable=False),
        sa.Column("drawdown_max", sa.Numeric, nullable=False),
        sa.Column("duree_drawdown", sa.Numeric, nullable=True),  # nullable: undefined if never in drawdown
        sa.Column("label_regime", sa.Text, nullable=False),
        sa.Column("probabilite_etat_stress", sa.Numeric, nullable=False),
        sa.Column("hmm_ground_truth_agreement", sa.Numeric, nullable=True),  # our own validation metric, not CDC schema
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="serving",
    )
    op.create_primary_key("pk_metriques_risque", "metriques_risque", ["run_id", "date"], schema="serving")

    op.create_table(
        "scenarios",
        sa.Column("scenario_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nom", sa.Text, nullable=False),  # base | optimiste | stress | choc
        sa.Column("chemins_p10", postgresql.JSONB, nullable=False),
        sa.Column("chemins_p50", postgresql.JSONB, nullable=False),
        sa.Column("chemins_p90", postgresql.JSONB, nullable=False),
        sa.Column("date_generation", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        schema="serving",
    )


def downgrade() -> None:
    op.drop_table("scenarios", schema="serving")
    op.drop_table("metriques_risque", schema="serving")
