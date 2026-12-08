"""Alembic environment -- version autonome pour le bundle entreprise, sans
dépendance à api/config.py (module Phase 1, absent de ce bundle). Lit
DATABASE_URL directement depuis la variable d'environnement, avec une
valeur par défaut cohérente avec le reste du projet (postgres/postgres
en local) -- mêmes migrations que le dépôt source (versions/ copié tel
quel), seul ce fichier diffère."""
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool, text

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

database_url = os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/veris_test")
config.set_main_option("sqlalchemy.url", database_url)

target_metadata = None

REQUIRED_SCHEMAS = ("raw", "clean", "features", "serving", "audit")


def _ensure_schemas(connection) -> None:
    for s in REQUIRED_SCHEMAS:
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {s}"))


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        _ensure_schemas(connection)
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
