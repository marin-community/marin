# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Make mutable source lifecycle and immutable stage evidence database-owned."""

from sqlalchemy import Connection, text

STATEMENTS = (
    "ALTER TABLE atlas_loads ADD COLUMN source_registry_snapshot JSONB, ADD COLUMN stage_receipts_snapshot JSONB",
    """
    CREATE TABLE atlas_source_registry (
        source_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        upstream_repo TEXT,
        upstream_revision TEXT,
        converter_module TEXT,
        intended_use TEXT,
        status TEXT NOT NULL CHECK (status IN ('Available','Pending','Excluded','Deprecated')),
        stage TEXT,
        owner TEXT,
        data_restriction TEXT NOT NULL DEFAULT 'open',
        content_withheld BOOLEAN NOT NULL DEFAULT FALSE,
        method_tags JSONB NOT NULL DEFAULT '[]'::jsonb,
        exclusion_claims JSONB NOT NULL DEFAULT '[]'::jsonb,
        pending_claims JSONB NOT NULL DEFAULT '[]'::jsonb,
        consumer_findings JSONB NOT NULL DEFAULT '[]'::jsonb,
        replacement_source_id TEXT,
        notes TEXT NOT NULL DEFAULT '',
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE atlas_stage_receipts (
        source_id TEXT NOT NULL,
        pin_sha256 TEXT NOT NULL,
        stage TEXT NOT NULL,
        impl_version TEXT NOT NULL,
        receipt_sha256 TEXT NOT NULL,
        receipt_uri TEXT NOT NULL,
        passed BOOLEAN NOT NULL,
        payload JSONB NOT NULL,
        recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (source_id, pin_sha256, stage, impl_version)
    )
    """,
    "CREATE INDEX atlas_stage_receipts_source_stage ON atlas_stage_receipts (source_id, stage, recorded_at DESC)",
    "CREATE INDEX atlas_stage_receipts_passed_stage ON atlas_stage_receipts (passed, stage)",
)


def upgrade(connection: Connection) -> None:
    """Install the source registry and stage receipt indexes."""
    for statement in STATEMENTS:
        connection.execute(text(statement))
