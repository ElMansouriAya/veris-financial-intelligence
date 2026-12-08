"""Add raw.batches.promu_clean -- lets dag_nettoyage know which VALID
batches it has already promoted, so a rerun/retry doesn't reprocess (and
potentially double-count via SCD2 history) an already-cleaned batch.

Revision ID: cab26244c32b
Revises: d04e28a70a7e
Create Date: 2026-07-04
"""
from alembic import op
import sqlalchemy as sa

revision = "cab26244c32b"
down_revision = "d04e28a70a7e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("batches", sa.Column("promu_clean", sa.Boolean, nullable=False, server_default=sa.false()),
                   schema="raw")


def downgrade() -> None:
    op.drop_column("batches", "promu_clean", schema="raw")
