# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record the use and tags each frozen load row inherited from its declaration.

The declaration travels with the load row so the projection serves the use and
tags the catalog states, and an undeclared source serves no use at all.
"""

from sqlalchemy import Connection, inspect, text

LOAD_SOURCES = "atlas_v2_load_sources"

DECLARATION_COLUMNS = (
    ("intended_use", "TEXT"),
    ("declared_tags_json", "JSONB"),
)


def upgrade(connection: Connection) -> None:
    """Add the frozen load row's declaration columns where the table lacks them."""
    existing = {column["name"] for column in inspect(connection).get_columns(LOAD_SOURCES)}
    for column, definition in DECLARATION_COLUMNS:
        if column in existing:
            continue
        connection.execute(text(f"ALTER TABLE {LOAD_SOURCES} ADD COLUMN {column} {definition}"))
