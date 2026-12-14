"""Alembic environment configuration for PostgreSQL + pgvector migrations."""

from __future__ import annotations

import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context

config = context.config

if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def _normalize_sqlalchemy_url(url: str) -> str:
    """Ensure PostgreSQL URLs use the installed psycopg v3 SQLAlchemy dialect."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def get_database_url() -> str:
    """Resolve explicit Alembic URL when requested, else DATABASE_URL, else alembic.ini."""
    ini_url = config.get_main_option("sqlalchemy.url") or ""
    if config.attributes.get("prefer_config_url") and ini_url:
        return _normalize_sqlalchemy_url(ini_url)
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url and (env_url.startswith("postgresql") or env_url.startswith("postgres")):
        return _normalize_sqlalchemy_url(env_url)
    return _normalize_sqlalchemy_url(ini_url)


target_metadata = None


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = get_database_url()

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
