# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Idempotent stub for m0005_source_registry_and_receipts (already applied on live c9742a15)."""

from sqlalchemy import Connection


def upgrade(connection: Connection) -> None:
    """Already applied on live c9742a15; no-op stub for schema_migrations parity."""
    return
