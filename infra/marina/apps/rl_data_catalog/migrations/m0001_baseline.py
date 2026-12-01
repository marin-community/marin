# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the pre-versioned Atlas schema on existing and fresh installations."""

from sqlalchemy import Connection, text

from ..server.schema import SCHEMA_SQL  # noqa: TID252


def upgrade(connection: Connection) -> None:
    """Install the baseline DDL, which also accepts the legacy schema in place."""
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))
    connection.execute(text("DROP TABLE IF EXISTS curation_catalog"))
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS catalog_reviews (
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                collection JSONB NOT NULL, updated_at TIMESTAMPTZ NOT NULL
            )
            """
        )
    )
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS review_artifacts (
                review_id TEXT NOT NULL, path TEXT NOT NULL, content TEXT NOT NULL,
                sha256 TEXT NOT NULL, PRIMARY KEY (review_id, path)
            )
            """
        )
    )
