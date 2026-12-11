"""Alembic uses the validated migration connection settings."""
import os

from alembic import context
from recon.db import assert_migration_environment, create_engine, load_migration_settings


def run_migrations_offline():
    context.configure(dialect_name='postgresql', version_table_schema='recon',
                      literal_binds=True, dialect_opts={'paramstyle': 'named'})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    engine = create_engine(load_migration_settings())
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, version_table_schema='recon')
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


assert_migration_environment(os.environ)
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
