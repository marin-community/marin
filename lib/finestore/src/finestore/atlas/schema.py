# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install the reviewable Atlas foundation without selecting a serving authority.

Migrations follow the Atlas numbered convention: one ``m####_*.py`` module per
upgrade exposing ``upgrade(connection)``, applied once each and recorded in
``atlas_ledger.schema_migrations``. ``m0001`` is a frozen snapshot of the
pre-authority schema; later changes are new modules, never edits.
"""

from hashlib import sha256
from importlib import import_module
from pathlib import Path

from sqlalchemy import Connection, text

MIGRATION_LOCK = 761220143
MIGRATIONS = Path(__file__).with_name("migrations")


def migration_names() -> tuple[str, ...]:
    return tuple(sorted(path.stem for path in MIGRATIONS.glob("m[0-9][0-9][0-9][0-9]_*.py")))


def migration_sql(name: str) -> tuple[str, ...]:
    """The ordered SQL statements a frozen migration applies."""
    module = import_module(f"{__package__}.migrations.{name}")
    return tuple(module.STATEMENTS)


def apply_migrations(connection: Connection) -> None:
    """Apply each numbered upgrade once within the caller's PostgreSQL transaction.

    Unknown or digest-divergent installed migrations fail the install; repeat
    calls verify the recorded digests without reapplying.
    """
    if connection.dialect.name != "postgresql":
        raise ValueError("Atlas foundation requires PostgreSQL")
    if not connection.in_transaction():
        raise ValueError("apply_migrations requires an explicit transaction")
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
    connection.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS atlas_ledger")
    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS atlas_ledger.schema_migrations "
        "(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    installed = {
        row.name: row.sha256
        for row in connection.execute(text("SELECT name,sha256 FROM atlas_ledger.schema_migrations"))
    }
    names = migration_names()
    if installed.keys() - set(names):
        raise ValueError("database has an unknown Atlas migration; use its matching code revision")
    for name in names:
        statements = migration_sql(name)
        digest = sha256("\n".join(statements).encode()).hexdigest()
        if name in installed:
            if installed[name] != digest:
                raise ValueError(f"installed Atlas migration {name} digest differs; add a new migration")
            continue
        import_module(f"{__package__}.migrations.{name}").upgrade(connection)
        connection.execute(
            text("INSERT INTO atlas_ledger.schema_migrations (name,sha256) VALUES (:name,:digest)"),
            {"name": name, "digest": digest},
        )
    connection.exec_driver_sql("SELECT atlas_ledger.install_dispatch_write_guards()")
