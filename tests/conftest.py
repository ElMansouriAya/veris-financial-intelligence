"""conftest.py pytest global.

Fournit :
- requires_postgres : marqueur/fixture qui SKIP automatiquement les tests
  si PostgreSQL n'est pas joignable sur
  postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test

Note : ce fichier était référencé par test_enterprise_persist.py mais
absent du bundle -- recrée conforme au commentaire de docstring de
ce test.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

PG_URL_DEFAULT = "postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test"


def _postgres_available() -> bool:
    try:
        engine = create_engine(PG_URL_DEFAULT, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            return conn.execute(text("SELECT 1")).scalar() == 1
    except Exception:
        return False


requires_postgres = pytest.mark.skipif(
    not _postgres_available(),
    reason="PostgreSQL non joignable sur postgres/postgres@localhost:5432/veris_test",
)
