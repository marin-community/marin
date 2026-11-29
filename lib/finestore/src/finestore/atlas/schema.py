# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install the reviewable Atlas foundation without selecting a serving authority."""

from hashlib import sha256
from importlib.resources import files

from sqlalchemy import Connection, text

MIGRATION_NAME = "0001_atlas_foundation"
MIGRATION_LOCK = 761220143


def foundation_sql() -> tuple[str, ...]:
    root = files("finestore.atlas").joinpath("sql")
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
    statements = foundation_sql()
    digest = sha256("\n".join(statements).encode()).hexdigest()
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
    connection.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS atlas_ledger")
    connection.exec_driver_sql(
        "CREATE TABLE IF NOT EXISTS atlas_ledger.migration "
        "(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, installed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    existing = connection.execute(
        text("SELECT sha256 FROM atlas_ledger.migration WHERE name=:name"), {"name": MIGRATION_NAME}
    ).scalar_one_or_none()
    if existing is not None:
        if existing != digest:
            raise ValueError("installed Atlas foundation digest differs; add a new migration")
        return
    for statement in statements:
        connection.exec_driver_sql(statement)
    connection.execute(
        text("INSERT INTO atlas_ledger.migration (name,sha256) VALUES (:name,:digest)"),
        {"name": MIGRATION_NAME, "digest": digest},
    )
