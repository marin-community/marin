# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Create isolated atlas_v2_* tables and partial unique indexes (zero mutation to legacy atlas_* tables)."""

from sqlalchemy import Connection

from ..server.atlas_v2_bridge import apply_atlas_v2_schema  # noqa: TID252


def upgrade(connection: Connection) -> None:
    """Apply idempotent CREATE TABLE IF NOT EXISTS atlas_v2_* DDL."""
    apply_atlas_v2_schema(connection)
