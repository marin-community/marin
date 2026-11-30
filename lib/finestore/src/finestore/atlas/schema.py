# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install the reviewable Atlas foundation without selecting a serving authority."""

from hashlib import sha256
from importlib.resources import files

from sqlalchemy import Connection, text

MIGRATION_NAME = "0001_atlas_foundation"
MIGRATION_LOCK = 761220143
MIGRATIONS = (
    (MIGRATION_NAME, "sql"),
    ("0002_execution_contracts", "migrations/0002"),
    ("0003_dispatch_attempt", "migrations/0003"),
    ("0004_dispatch_claims", "migrations/0004"),
)


def foundation_sql() -> tuple[str, ...]:
    return _sql_files("sql")


def _sql_files(directory: str) -> tuple[str, ...]:
    root = files("finestore.atlas").joinpath(directory)
    return tuple(path.read_text(encoding="utf-8") for path in sorted(root.iterdir(), key=lambda item: item.name))


def install_schema(connection: Connection) -> None:
    """Install within the caller's PostgreSQL transaction; repeat calls verify its digest.

    This creates the isolated atlas_ledger namespace. It does not read or change
    public.atlas_source_lifecycle, atlas_current, serving views, roles or credentials.
    """
    if connection.dialect.name != "postgresql":
        raise ValueError("Atlas foundation requires PostgreSQL")
    if not connection.in_transaction():
        raise ValueError("install_schema requires an explicit transaction")
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
    connection.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS atlas_ledger")
    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS atlas_ledger.migration "
        "(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, installed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    installed = {
        row.name: row.sha256 for row in connection.execute(text("SELECT name,sha256 FROM atlas_ledger.migration"))
    }
    if installed.keys() - {name for name, _ in MIGRATIONS}:
        raise ValueError("database has an unknown Atlas migration; use its matching code revision")
    for name, directory in MIGRATIONS:
        statements = _sql_files(directory)
        digest = sha256("\n".join(statements).encode()).hexdigest()
        if name in installed:
            if installed[name] != digest:
                raise ValueError(f"installed Atlas migration {name} digest differs; add a new migration")
            continue
        for statement in statements:
            connection.exec_driver_sql(statement)
        connection.execute(
            text("INSERT INTO atlas_ledger.migration (name,sha256) VALUES (:name,:digest)"),
            {"name": name, "digest": digest},
        )
    connection.exec_driver_sql("SELECT atlas_ledger.install_dispatch_write_guards()")
