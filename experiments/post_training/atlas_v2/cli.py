# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 CLI commands for status, revocation, spec sync, planning, projection, and clean-room parity."""

import json
import sys
from dataclasses import asdict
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
from experiments.post_training.atlas_v2.models import PER_SOURCE_STAGES, StageName, is_blocked_receipt
from experiments.post_training.atlas_v2.projection import (
    project_api_load_meta,
    project_api_sources,
    project_api_status,
)
from experiments.post_training.atlas_v2.runner import (
    format_infra_action_list,
    group_action_items,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync

_POSTGRES_PREFIXES = ("postgresql://", "postgresql+pg8000://", "postgresql+psycopg://")


def _open_db(dsn: str) -> AtlasDb:
    if dsn.startswith(_POSTGRES_PREFIXES):
        db = PostgresAtlasDb(dsn)
        db.ensure_schema()
        return db
    path = dsn.removeprefix("sqlite:///") if dsn.startswith("sqlite:///") else dsn
    return LocalAtlasDb(path)


def _open_local_clean_room_db(dsn: str) -> LocalAtlasDb:
    if dsn.startswith(_POSTGRES_PREFIXES):
        raise click.UsageError("clean-room commands are restricted to local SQLite / :memory: databases")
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
    event = revoke_source(db, source_id=source_id, stage=StageName(stage), reason=reason)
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
    """Print the current live Atlas data pointer (`atlas_v2_current`)."""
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
            },
            sort_keys=True,
        )
    )


@cli.command(name="clean-room-recreate")
@click.option("--dsn", default=":memory:", show_default=True, help="Local SQLite path or :memory:.")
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
    """Recreate the Atlas catalog state machine in an isolated local SQLite DB."""
    snapshots = (
        load_reference_json(reference_json)
        if reference_json is not None
        else fetch_live_v49_reference(applet_id=applet_id)
    )
    db = _open_local_clean_room_db(dsn)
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
@click.option("--dsn", default=":memory:", show_default=True, help="Local SQLite path or :memory:.")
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
    """Recreate the catalog in a local clean-room DB and verify 100% status/reason parity + invariants."""
    snapshots = (
        load_reference_json(reference_json)
        if reference_json is not None
        else fetch_live_v49_reference(applet_id=applet_id)
    )
    db = _open_local_clean_room_db(dsn)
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
@click.option("--on-main/--branch", default=False, show_default=True, help="Whether specs are synced from origin/main.")
def spec_sync_cmd(dsn: str, source_ids: tuple[str, ...], on_main: bool) -> None:
    """Run Stage 0 spec_sync over real origin/main RLSource declarations."""
    git_sha = current_git_sha()
    specs = load_origin_main_sources(spec_commit_sha=git_sha, source_ids=source_ids or None)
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


@cli.command(name="plan")
@click.option("--dsn", default=":memory:", show_default=True, help="Target Atlas DB (SQLite path or Postgres DSN).")
@click.option("--source", "source_ids", multiple=True, help="Source ID(s) to reconcile and plan.")
@click.option("--all", "run_all", is_flag=True, default=False, help="Select all origin/main sources.")
@click.option("--on-main/--branch", default=False, show_default=True, help="Whether specs are on origin/main.")
def plan_cmd(dsn: str, source_ids: tuple[str, ...], run_all: bool, on_main: bool) -> None:
    """Reconcile specs via Stage 0, compute the next due stage per source, and print open Infra Action List."""
    if not run_all and not source_ids:
        raise click.UsageError("Specify --source <id> or --all")
    git_sha = current_git_sha()
    specs = load_origin_main_sources(spec_commit_sha=git_sha, source_ids=None if run_all else source_ids)
    db = _open_db(dsn)
    revocations = run_spec_sync(db=db, specs=specs, git_commit_sha=git_sha, on_main=on_main)

    plan: list[dict[str, object]] = []
    for spec in specs:
        valid = db.get_valid_receipts(spec.source_id)
        if any(is_blocked_receipt(r) for r in valid.values()):
            next_due = None
        else:
            next_due = next((s.value for s in PER_SOURCE_STAGES if s not in valid), None)
        plan.append({"source_id": spec.source_id, "next_stage": next_due, "valid_count": len(valid)})

    grouped_actions = group_action_items(db.list_all_open_action_items())
    click.echo(
        json.dumps(
            {
                "git_commit_sha": git_sha,
                "sources_selected": len(specs),
                "revocations": len(revocations),
                "plan": plan,
                "action_list": [asdict(a) for a in grouped_actions],
                "action_list_text": format_infra_action_list(grouped_actions),
            },
            sort_keys=True,
        )
    )


@cli.command(name="project-load")
@click.option("--dsn", required=True, help="Atlas DB (SQLite path or Postgres DSN).")
@click.option("--load-id", required=True, help="Immutable load_id to project into rl_data_catalog API shapes.")
def project_load_cmd(dsn: str, load_id: str) -> None:
    """Project an immutable load_id into /api/load-meta, /api/sources, and /api/status JSON."""
    db = _open_db(dsn)
    click.echo(
        json.dumps(
            {
                "load_meta": project_api_load_meta(db, load_id),
                "status": project_api_status(db, load_id),
                "sources": project_api_sources(db, load_id),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    cli()
