"""Add label_regime/probabilite_etat_stress to features.ts_features_total.

Found by actually running risk/engine.py against real data, not by
review: Phase 4 reserved these two columns on features.ts_features_ca
(per produit x canal), but Phase 5's aggregate table -- the one the
forecasting AND risk engines actually read from, matching the '1 serie
principale' scoping -- was created afterward and never got them. The
per-combo table's reservation is harmless to leave as-is (a reasonable
future hook for disaggregated regime-conditioning), but the aggregate
table is where risk/engine.py needs to write the real, HMM-detected
values.

Revision ID: dd2288b72451
Revises: 81a47c5c0249
Create Date: 2026-07-06
"""
from alembic import op
import sqlalchemy as sa

revision = "dd2288b72451"
down_revision = "81a47c5c0249"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("ts_features_total", sa.Column("label_regime", sa.Integer, nullable=True), schema="features")
    op.add_column("ts_features_total", sa.Column("probabilite_etat_stress", sa.Numeric, nullable=True),
                   schema="features")


def downgrade() -> None:
    op.drop_column("ts_features_total", "probabilite_etat_stress", schema="features")
    op.drop_column("ts_features_total", "label_regime", schema="features")
