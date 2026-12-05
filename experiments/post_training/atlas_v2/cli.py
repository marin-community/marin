# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas CLI commands for status, receipt revocation, and the live pointer."""

import json
import sys
from pathlib import Path

import click

from experiments.post_training.atlas_v2.adapters.source_specs import (
    current_git_sha,
    load_origin_main_sources,
)
from experiments.post_training.atlas_v2.clean_room import (
    LIVE_ATLAS_APPLET_ID,
    fetch_live_v49_reference,
    load_reference_json,
    recreate_catalog_clean_room,
    verify_clean_room_parity,
)
from experiments.post_training.atlas_v2.db import (
    AtlasDb,
    LocalAtlasDb,
    PostgresAtlasDb,
    revoke_source,
)
from experiments.post_training.atlas_v2.models import StageName
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync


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


@cli.command(name="clean-room-recreate")
@click.option("--dsn", default=":memory:", show_default=True, help="Target clean-room DB (SQLite path or Postgres DSN).")
@click.option(
    "--reference-json",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local reference JSON instead of read-only live Marina query.",
)
@click.option(
    "--applet-id",
    default=LIVE_ATLAS_APPLET_ID,
    show_default=True,
    help="Live Marina applet ID for read-only reference query.",
)
def clean_room_recreate_cmd(dsn: str, reference_json: Path | None, applet_id: str) -> None:
    """Recreate the Atlas catalog in a fresh clean-room DB via Atlas v2 stages."""
    snapshots = (
        load_reference_json(reference_json)
        if reference_json is not None
        else fetch_live_v49_reference(applet_id=applet_id)
    )
    db = _open_db(dsn)
    summary = recreate_catalog_clean_room(db=db, snapshots=snapshots)
    click.echo(
        json.dumps(
            {
                "run_id": str(summary.run_id),
                "load_id": summary.load_id,
                "total_sources": summary.total_sources,
                "status_counts": summary.status_counts,
                "excluded_by_stage": summary.excluded_by_stage,
                "excluded_by_reason": summary.excluded_by_reason,
                "pending_by_hold_stage": summary.pending_by_hold_stage,
                "action_list_groups": len(summary.action_list),
                "elapsed_seconds": round(summary.elapsed_seconds, 4),
            },
            sort_keys=True,
        )
    )


@cli.command(name="verify-parity")
@click.option("--dsn", default=":memory:", show_default=True, help="Target clean-room DB (SQLite path or Postgres DSN).")
@click.option(
    "--reference-json",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local reference JSON instead of read-only live Marina query.",
)
@click.option(
    "--applet-id",
    default=LIVE_ATLAS_APPLET_ID,
    show_default=True,
    help="Live Marina applet ID for read-only reference query.",
)
def verify_parity_cmd(dsn: str, reference_json: Path | None, applet_id: str) -> None:
    """Recreate the catalog in a clean-room DB and verify 100% parity + Atlas v2 invariants."""
    snapshots = (
        load_reference_json(reference_json)
        if reference_json is not None
        else fetch_live_v49_reference(applet_id=applet_id)
    )
    db = _open_db(dsn)
    summary = recreate_catalog_clean_room(db=db, snapshots=snapshots)
    report = verify_clean_room_parity(db=db, reference=snapshots, load_id=summary.load_id)
    click.echo(
        json.dumps(
            {
                "ok": report.ok,
                "load_id": summary.load_id,
                "elapsed_seconds": round(summary.elapsed_seconds, 4),
                "total_live": report.total_live,
                "total_recreated": report.total_recreated,
                "live_status_counts": report.live_status_counts,
                "recreated_status_counts": report.recreated_status_counts,
                "excluded_by_stage": summary.excluded_by_stage,
                "excluded_reason_counts": report.excluded_reason_counts,
                "pending_by_hold_stage": summary.pending_by_hold_stage,
                "mismatches": report.mismatches,
                "invariant_errors": report.invariant_errors,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not report.ok:
        sys.exit(1)


@cli.command(name="spec-sync")
@click.option("--dsn", default=":memory:", show_default=True, help="Target Atlas DB (SQLite path or Postgres DSN).")
@click.option("--source", "source_ids", multiple=True, help="Optional source IDs to sync (defaults to all).")
@click.option("--on-main/--branch", default=True, show_default=True, help="Whether specs are synced from origin/main.")
def spec_sync_cmd(dsn: str, source_ids: tuple[str, ...], on_main: bool) -> None:
    """Run Stage 0 spec_sync over real origin/main RLSource declarations."""
    git_sha = current_git_sha()
    specs = load_origin_main_sources(
        spec_commit_sha=git_sha,
        source_ids=source_ids or None,
    )
    db = _open_db(dsn)
    events = run_spec_sync(db=db, specs=specs, git_commit_sha=git_sha, on_main=on_main)
    click.echo(
        json.dumps(
            {
                "git_commit_sha": git_sha,
                "sources_checked": len(specs),
                "revocation_events": [
                    {
                        "source_id": e.source_id,
                        "revoked_stages": [s.value for s in e.revoked_stages],
                        "reasons": e.reasons,
                        "demoted_from_available": e.demoted_from_available,
                    }
                    for e in events
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    cli()
