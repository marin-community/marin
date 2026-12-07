# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install only the frozen first Atlas migration for real upgrade behavior tests."""

from hashlib import sha256
from importlib import import_module

from sqlalchemy import Connection, text

from finestore.atlas.schema import MIGRATION_LOCK, migration_names, migration_sql

FIRST_MIGRATION = migration_names()[0]


def install_first_migration_only(connection: Connection) -> str:
    statements = migration_sql(FIRST_MIGRATION)
    digest = sha256("\n".join(statements).encode()).hexdigest()
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
    connection.exec_driver_sql("CREATE SCHEMA atlas_ledger")
    connection.exec_driver_sql(
        "CREATE TABLE atlas_ledger.schema_migrations "
        "(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    import_module(f"finestore.atlas.migrations.{FIRST_MIGRATION}").upgrade(connection)
    connection.execute(
        text("INSERT INTO atlas_ledger.schema_migrations (name,sha256) VALUES (:name,:digest)"),
        {"name": FIRST_MIGRATION, "digest": digest},
    )
    return digest
