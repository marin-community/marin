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


def upgrade(connection: Connection) -> None:
    """Add the served-declaration column and the SFT inventory digest where they are missing."""
    source_columns = {column["name"] for column in inspect(connection).get_columns(LOAD_SOURCES)}
    if "declaration" not in source_columns:
        connection.execute(text(f"ALTER TABLE {LOAD_SOURCES} ADD COLUMN declaration JSONB"))
    load_columns = {column["name"] for column in inspect(connection).get_columns(LOADS)}
    if "sft_inventory_sha256" not in load_columns:
        connection.execute(text(f"ALTER TABLE {LOADS} ADD COLUMN sft_inventory_sha256 TEXT"))
