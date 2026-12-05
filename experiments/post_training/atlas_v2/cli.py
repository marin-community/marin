# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoints for Atlas v2 (`atlas-run`, `atlas-revoke`, `atlas-release`)."""

import json

import click

from experiments.post_training.atlas_v2.db import (
    AtlasDb,
    LocalAtlasDb,
    PostgresAtlasDb,
    revoke_source,
)
from experiments.post_training.atlas_v2.models import StageName


def _open_db(dsn: str) -> AtlasDb:
    if dsn.startswith(("postgresql://", "postgresql+pg8000://", "postgresql+psycopg://")):
        db = PostgresAtlasDb(dsn)
        db.ensure_schema()
        return db
    path = dsn.removeprefix("sqlite:///") if dsn.startswith("sqlite:///") else dsn
    return LocalAtlasDb(path)


@click.group(name="atlas")
def cli() -> None:
    """Atlas v2 minimal DB-first RL data pipeline."""


@cli.command(name="revoke")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option("--source", "source_id", required=True, help="Source ID to revoke.")
@click.option(
    "--stage",
    type=click.Choice([s.value for s in StageName]),
    required=True,
    help="Stage to revoke (cascades to dependent downstream stages).",
)
@click.option("--reason", required=True, help="Mandatory audit reason for revocation.")
def revoke_cmd(dsn: str, source_id: str, stage: str, reason: str) -> None:
    """Authorized receipt revocation (`atlas-revoke`) with transactional downstream cascade."""
    db = _open_db(dsn)
    event = revoke_source(
        db,
        source_id=source_id,
        stage=StageName(stage),
        reason=reason,
    )
    click.echo(
        json.dumps(
            {
                "source_id": event.source_id,
                "revoked_stages": [s.value for s in event.revoked_stages],
                "reasons": event.reasons,
                "demoted_from_available": event.demoted_from_available,
            },
            sort_keys=True,
        )
    )


@cli.command(name="status")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option("--source", "source_id", required=True, help="Source ID to inspect.")
def status_cmd(dsn: str, source_id: str) -> None:
    """Inspect a source's registry status and valid stage receipts."""
    db = _open_db(dsn)
    row = db.get_registry_row(source_id)
    receipts = db.get_valid_receipts(source_id)
    payload = {
        "source_id": source_id,
        "status": row.status.value if row is not None else None,
        "exclusion_reason": row.exclusion_reason if row is not None else None,
        "final_task_count": row.final_task_count if row is not None else None,
        "valid_stages": [s.value for s in sorted(receipts.keys(), key=lambda x: x.value)],
    }
    click.echo(json.dumps(payload, sort_keys=True))


@cli.command(name="current")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
def current_cmd(dsn: str) -> None:
    """Print the current live Atlas pointer (`atlas_current`)."""
    db = _open_db(dsn)
    current = db.get_atlas_current()
    if current is None:
        click.echo(json.dumps({"live": None}))
        return
    click.echo(
        json.dumps(
            {
                "load_id": current.load_id,
                "previous_load_id": current.previous_load_id,
                "app_sha": current.app_sha,
                "marina_revision": current.marina_revision,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    cli()
