# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the declaration and inventory digest of a source the catalog does not carry.

A Datakit SFT decision has no TaskSpec catalog row, so its declaration is the
registration-receipt projection the release published. The frozen load row
carries that declaration, which lets the release serve exactly the evidence it
shipped without writing the sealed catalog loads, and the load records the
inventory digest it froze.
"""

from sqlalchemy import Connection, inspect, text

LOAD_SOURCES = "atlas_v2_load_sources"
LOADS = "atlas_v2_loads"


def _add_missing(connection: Connection, table: str, column: str, definition: str) -> None:
    """Add one column when its table exists and the column is missing."""
    if not inspect(connection).has_table(table):
        return
    if column in {existing["name"] for existing in inspect(connection).get_columns(table)}:
        return
    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {definition}"))


def upgrade(connection: Connection) -> None:
    """Add the served-declaration column and the SFT inventory digest where they are missing."""
    _add_missing(connection, LOAD_SOURCES, "declaration", "JSONB")
    _add_missing(connection, LOADS, "sft_inventory_sha256", "TEXT")
