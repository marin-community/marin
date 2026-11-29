# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install the immutable first Atlas migration for real upgrade behavior tests."""

from hashlib import sha256

from sqlalchemy import Connection, text

from finestore.atlas.schema import MIGRATION_NAME, foundation_sql


def install_foundation_only(connection: Connection) -> str:
    statements = foundation_sql()
    digest = sha256("\n".join(statements).encode()).hexdigest()
    connection.exec_driver_sql("CREATE SCHEMA atlas_ledger")
    connection.exec_driver_sql(
        "CREATE TABLE atlas_ledger.migration "
        "(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,installed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    for statement in statements:
        connection.exec_driver_sql(statement)
    connection.execute(
        text("INSERT INTO atlas_ledger.migration (name,sha256) VALUES (:name,:digest)"),
        {"name": MIGRATION_NAME, "digest": digest},
    )
    return digest
