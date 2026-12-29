# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 CLI commands for status, revocation, spec sync, planning, projection, and clean-room parity."""

import json
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import click
from rigging.secrets import SecretResolutionError, require_secret

from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HeadlessPlaywrightSmokeRunner,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
    current_git_sha,
    declaration_license_ids,
    load_checkout_sources,
)
from experiments.post_training.atlas_v2.clean_room import (
    LIVE_ATLAS_APPLET_ID,
    CleanRoomSummary,
    LiveSourceSnapshot,
    fetch_live_catalog_reference,
    load_reference_json,
    recreate_catalog_clean_room,
    verify_clean_room_parity,
)
from experiments.post_training.atlas_v2.db import (
    POSTGRES_DSN_PREFIXES,
    AtlasDb,
    LocalAtlasDb,
    deprecate_source,
    open_atlas_db,
    revoke_source,
)
from experiments.post_training.atlas_v2.enrichment.cross_source_overlap import (
    DEFAULT_EXACT_THRESHOLD,
    DEFAULT_JACCARD_THRESHOLD,
    compute_cross_source_overlap,
)
from experiments.post_training.atlas_v2.enrichment.qc_drop import (
    DEFAULT_DROP_VERDICTS,
    QcDropApproach,
    run_qc_drop,
)
from experiments.post_training.atlas_v2.iris_worker import (
    NoopEnvBuilder,
    NoopQcJudge,
    NoopTriageJudge,
)
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    ControlMode,
    SourceFormat,
    StageName,
    TaskSpec,
    is_blocked_receipt,
)
from experiments.post_training.atlas_v2.projection import (
    project_api_load_meta,
    project_api_sources,
    project_api_status,
)
from experiments.post_training.atlas_v2.release.compat_probe import PlaywrightSmokeReport, run_compat_probe
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import (
    PerSourceDeps,
    format_infra_action_list,
    group_action_items,
    run_batch_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher
from experiments.post_training.atlas_v2.stages.commit_db import git_is_ancestor
from experiments.post_training.atlas_v2.stages.decontaminate import LocalSmokeDecontaminator
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.runtime_check import ControlRunResult
from experiments.post_training.atlas_v2.stages.spec_sync import (
    detect_spec_drift,
    format_drift_summary,
    run_spec_sync,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.atlas_v2.wave_launch import (
    DEFAULT_ATLAS_WAVE_CPU,
    DEFAULT_ATLAS_WAVE_DISK,
    DEFAULT_ATLAS_WAVE_MEMORY,
    DEFAULT_IRIS_CLUSTER,
    DEFAULT_TARGET_CLUSTER,
    build_wave_launch_spec,
    submit_wave_launch,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.sources import all_sources


def _open_db(dsn: str) -> AtlasDb:
    try:
        return open_atlas_db(dsn)
    except ValueError as error:
        raise click.BadParameter(str(error), param_hint="--dsn") from error


def _open_local_clean_room_db(dsn: str) -> LocalAtlasDb:
    if dsn.startswith(POSTGRES_DSN_PREFIXES):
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
                "entry_stage": event.entry_stage.value if event.entry_stage is not None else None,
            },
            sort_keys=True,
        )
    )


def _due_stages(db: AtlasDb, source_id: str) -> list[str]:
    valid = db.get_valid_receipts(source_id)
    return [stage.value for stage in PER_SOURCE_STAGES if stage not in valid]


@cli.command(name="improve")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option("--source", "source_id", required=True, help="Source ID to improve.")
@click.option(
    "--from-stage",
    "from_stage",
    type=click.Choice([s.value for s in StageName]),
    required=True,
    help="Earliest stage to revoke (cascades to dependent downstream stages).",
)
@click.option("--reason", required=True, help="Mandatory audit reason for the revocation.")
def improve_cmd(dsn: str, source_id: str, from_stage: str, reason: str) -> None:
    """Revoke receipts and queue the source for reprocessing by the worker."""
    db = _open_db(dsn)
    event = revoke_source(
        db, source_id=source_id, stage=StageName(from_stage), reason=reason, revoked_by_stage="atlas-improve"
    )
    click.echo(
        json.dumps(
            {
                "source_id": source_id,
                "revoked_stages": [s.value for s in event.revoked_stages],
                "reasons": event.reasons,
                "demoted_from_available": event.demoted_from_available,
                "entry_stage": event.entry_stage.value if event.entry_stage is not None else None,
                "due_stages": _due_stages(db, source_id),
            },
            sort_keys=True,
        )
    )


@cli.command(name="qc-drop")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option("--source", "source_id", required=True, help="Available source ID to prune.")
@click.option(
    "--approach",
    type=click.Choice([a.value for a in QcDropApproach]),
    default=QcDropApproach.QC_PANEL.value,
    show_default=True,
    help="Drop-QC approach: stored Stage 7 QC panel verdicts or per-task math grader reply checks.",
)
@click.option(
    "--drop-verdicts",
    default=",".join(DEFAULT_DROP_VERDICTS),
    show_default=True,
    help="Comma-separated QC panel verdicts whose task rows are dropped (used with --approach qc_panel).",
)
@click.option(
    "--storage-root",
    required=True,
    help="Object storage root holding the QC panel and tasks.parquet.",
)
@click.option(
    "--commit-sha",
    default=None,
    help="Explicit git commit SHA for the new dedup receipt (required in Iris containers without .git).",
)
def qc_drop_cmd(
    dsn: str,
    source_id: str,
    approach: str,
    drop_verdicts: str,
    storage_root: str,
    commit_sha: str | None,
) -> None:
    """Prune defective tasks and queue the remaining stages for the worker."""
    db = _open_db(dsn)
    store = open_object_store(storage_root)
    resolved_sha = commit_sha or current_git_sha()
    result = run_qc_drop(
        db=db,
        store=store,
        source_id=source_id,
        stage_commit_sha=resolved_sha,
        approach=QcDropApproach(approach),
        drop_verdicts=tuple(v.strip() for v in drop_verdicts.split(",") if v.strip()),
        storage_root=storage_root,
    )
    payload: dict[str, Any] = {
        "source_id": source_id,
        "approach": result.approach.value,
        "dropped_task_keys": result.dropped_task_keys,
        "dropped_count": len(result.dropped_task_keys),
        "retained_tasks": result.retained_tasks,
        "parent_tasks": result.parent_tasks,
        "drop_list_uri": result.drop_list_uri,
        "drop_list_sha256": result.drop_list_sha256,
        "revoked_stages": [s.value for s in result.revocation_event.revoked_stages],
        "due_stages": _due_stages(db, source_id),
    }
    if result.check_failure_counts:
        payload["check_failure_counts"] = result.check_failure_counts
    click.echo(json.dumps(payload, sort_keys=True))


@cli.command(name="deprecate")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option("--source", "source_id", required=True, help="Source ID to deprecate.")
@click.option(
    "--replacement",
    "replacement_source_id",
    default=None,
    help="Existing non-deprecated replacement source ID (omit if retired without replacement).",
)
@click.option("--reason", required=True, help="Mandatory audit reason for deprecation.")
def deprecate_cmd(dsn: str, source_id: str, replacement_source_id: str | None, reason: str) -> None:
    """Deprecate a source with an audit record and optional replacement."""
    db = _open_db(dsn)
    try:
        event = deprecate_source(
            db,
            source_id=source_id,
            replacement_source_id=replacement_source_id,
            reason=reason,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            {
                "event_id": str(event.event_id),
                "source_id": event.source_id,
                "previous_status": event.previous_status.value,
                "status": "Deprecated",
                "replacement_source_id": event.replacement_source_id,
                "reason": event.reason,
                "created_at": event.created_at.isoformat(),
            },
            sort_keys=True,
        )
    )


@cli.command(name="enrich-overlap")
@click.option("--dsn", required=True, help="Postgres DSN or SQLite path.")
@click.option(
    "--storage-root",
    required=True,
    help="Object storage root (s3://... or local directory) holding Stage 4 fingerprints.",
)
@click.option("--exact-threshold", type=float, default=DEFAULT_EXACT_THRESHOLD, show_default=True)
@click.option("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD, show_default=True)
def enrich_overlap_cmd(dsn: str, storage_root: str, exact_threshold: float, jaccard_threshold: float) -> None:
    """Compute cross-source overlap across Available sources and persist duplicate_groups."""
    db = _open_db(dsn)
    store = open_object_store(storage_root)
    overlaps, members = compute_cross_source_overlap(
        db=db,
        store=store,
        exact_threshold=exact_threshold,
        jaccard_threshold=jaccard_threshold,
    )
    click.echo(
        json.dumps(
            {
                "overlap_pairs": len(overlaps),
                "duplicate_group_members": len(members),
                "overlaps": [
                    {
                        "source_a": o.source_a,
                        "source_b": o.source_b,
                        "exact_containment": o.exact_containment,
                        "minhash_jaccard": o.minhash_jaccard,
                        "shared_exact_prompts": o.shared_exact_prompts,
                        "label": o.verdict.label.value,
                    }
                    for o in overlaps
                ],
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
        "replacement_source_id": row.replacement_source_id if row is not None else None,
        "final_task_count": row.final_task_count if row is not None else None,
        "drift": row.source_drift.to_dict() if row is not None and row.source_drift is not None else None,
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
    _db, summary, _snapshots = _recreate_local_catalog(dsn, reference_json, applet_id)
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


def _recreate_local_catalog(
    dsn: str, reference_json: Path | None, applet_id: str
) -> tuple[LocalAtlasDb, CleanRoomSummary, list[LiveSourceSnapshot]]:
    """Load the reference catalog and replay it into the local clean-room database."""
    snapshots = (
        load_reference_json(reference_json)
        if reference_json is not None
        else fetch_live_catalog_reference(applet_id=applet_id)
    )
    db = _open_local_clean_room_db(dsn)
    return db, recreate_catalog_clean_room(db=db, snapshots=snapshots), snapshots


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
    """Check that recorded source outcomes map into the local v2 catalog schema."""
    db, summary, snapshots = _recreate_local_catalog(dsn, reference_json, applet_id)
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


def _spec_checkout_sha(*, on_main: bool) -> str:
    git_sha = current_git_sha()
    if on_main:
        try:
            main_sha = current_git_sha(ref="refs/remotes/origin/main")
        except subprocess.CalledProcessError as error:
            raise click.UsageError("--on-main requires origin/main to be available") from error
        if not git_is_ancestor(git_sha, main_sha):
            raise click.UsageError(f"HEAD ({git_sha[:10]}) is not on origin/main")
    return git_sha


@cli.command(name="spec-sync")
@click.option("--dsn", default=":memory:", show_default=True, help="Target Atlas DB (SQLite path or Postgres DSN).")
@click.option("--source", "source_ids", multiple=True, help="Optional source IDs to sync (defaults to all).")
@click.option("--on-main/--branch", default=False, show_default=True, help="Require HEAD to be on origin/main.")
def spec_sync_cmd(dsn: str, source_ids: tuple[str, ...], on_main: bool) -> None:
    """Run Stage 0 spec_sync over the checkout's RLSource declarations."""
    git_sha = _spec_checkout_sha(on_main=on_main)
    specs = load_checkout_sources(spec_commit_sha=git_sha, source_ids=source_ids or None)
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
                        "entry_stage": e.entry_stage.value if e.entry_stage is not None else None,
                    }
                    for e in events
                ],
            },
            sort_keys=True,
        )
    )


def _open_existing_db(dsn: str) -> AtlasDb:
    """Open the Atlas DB read target, refusing to create a new SQLite catalog."""
    local_path = dsn.removeprefix("sqlite:///") if dsn.startswith("sqlite:///") else dsn
    if not dsn.startswith(POSTGRES_DSN_PREFIXES) and local_path != ":memory:":
        _require_atlas_catalog(local_path)
    return _open_db(dsn)


DRIFT_REPORT_URI_PREFIXES: tuple[str, ...] = ("s3://", "gs://", "r2://")
# The table the drift report reads: a local file without it is not an Atlas catalog.
DRIFT_BASELINE_TABLE = "atlas_v2_source_registry"
ATLAS_DSN_SECRET = "ATLAS_DSN"


def _drift_report_dsn(dsn: str | None) -> str:
    """Resolve the Atlas DSN from the flag or the ATLAS_DSN secret so job commands never carry it."""
    if dsn is not None:
        return dsn
    try:
        return require_secret(ATLAS_DSN_SECRET)
    except SecretResolutionError as error:
        raise click.UsageError(f"pass --dsn or provide the {ATLAS_DSN_SECRET} secret: {error}") from error


def _require_atlas_catalog(local_path: str) -> None:
    """Refuse a local SQLite target that is not an Atlas catalog.

    Opening a SQLite file that merely exists creates the Atlas tables in it, so a mistyped path to
    any other database would both mutate that file and report every source as new. Read the schema
    read-only and require the registry table the drift report reads.
    """
    if not Path(local_path).exists():
        raise click.BadParameter(f"no Atlas database at {local_path}", param_hint="--dsn")
    try:
        with closing(sqlite3.connect(f"file:{local_path}?mode=ro", uri=True)) as conn:
            present = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (DRIFT_BASELINE_TABLE,),
            ).fetchone()
    except sqlite3.Error as error:
        raise click.BadParameter(f"cannot read an Atlas catalog at {local_path}: {error}", param_hint="--dsn") from error
    if present is None:
        raise click.BadParameter(f"no Atlas catalog schema at {local_path}", param_hint="--dsn")


def _require_report_uri(output_uri: str) -> None:
    if not output_uri.startswith(DRIFT_REPORT_URI_PREFIXES):
        raise click.BadParameter(
            "requires an s3://, gs://, or r2:// URI",
            param_hint="--output-uri",
        )


def _write_report_json(output_uri: str, payload: dict[str, Any]) -> str:
    """Write one immutable JSON report object and return its URI."""
    _require_report_uri(output_uri)
    store = open_object_store(output_uri)
    written_uri, _sha256 = store.write_bytes_immutable(
        output_uri,
        json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
    )
    return written_uri


def _drift_report_commit_sha(commit_sha: str | None) -> str:
    if commit_sha is not None:
        return commit_sha
    return _spec_checkout_sha(on_main=True)


@cli.command(name="drift-report")
@click.option(
    "--dsn",
    default=None,
    help=f"Atlas DB (SQLite path or Postgres DSN); defaults to the {ATLAS_DSN_SECRET} secret.",
)
@click.option(
    "--commit-sha",
    default=None,
    help="origin/main commit SHA that the declared specs belong to (required in checkouts without origin/main).",
)
@click.option("--source", "source_ids", multiple=True, help="Optional source IDs to check (defaults to all).")
@click.option("--json", "as_json", is_flag=True, default=False, help="Print the whole drift report as JSON.")
@click.option("--output-uri", default=None, help="Optional s3://, gs://, or r2:// URI for the JSON report.")
def drift_report_cmd(
    dsn: str | None,
    commit_sha: str | None,
    source_ids: tuple[str, ...],
    as_json: bool,
    output_uri: str | None,
) -> None:
    """Report spec drift against stored registry digests without revoking stages or writing rows."""
    git_sha = _drift_report_commit_sha(commit_sha)
    if output_uri is not None:
        _require_report_uri(output_uri)
    db = _open_existing_db(_drift_report_dsn(dsn))
    specs = load_checkout_sources(spec_commit_sha=git_sha, source_ids=source_ids or None)
    report = detect_spec_drift(db=db, specs=specs, git_commit_sha=git_sha, source_ids=source_ids or None)
    payload = report.to_dict()
    report_uri = _write_report_json(output_uri, payload) if output_uri is not None else None
    if report_uri is not None:
        payload["report_uri"] = report_uri
    if as_json:
        click.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    click.echo(format_drift_summary(report))
    if report_uri is not None:
        click.echo(f"report: {report_uri}")


@cli.command(name="plan")
@click.option("--dsn", default=":memory:", show_default=True, help="Target Atlas DB (SQLite path or Postgres DSN).")
@click.option("--source", "source_ids", multiple=True, help="Source ID(s) to reconcile and plan.")
@click.option("--all", "run_all", is_flag=True, default=False, help="Select all sources in the checkout.")
@click.option("--on-main/--branch", default=False, show_default=True, help="Require HEAD to be on origin/main.")
def plan_cmd(dsn: str, source_ids: tuple[str, ...], run_all: bool, on_main: bool) -> None:
    """Reconcile specs via Stage 0, compute the next due stage per source, and print open Infra Action List."""
    if not run_all and not source_ids:
        raise click.UsageError("Specify --source <id> or --all")
    git_sha = _spec_checkout_sha(on_main=on_main)
    specs = load_checkout_sources(spec_commit_sha=git_sha, source_ids=None if run_all else source_ids)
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


class _CleanRoomRuntimeRunner:
    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult:
        run_oracle = control_mode == ControlMode.NOOP_AND_ORACLE
        return ControlRunResult(
            controls_tested=len(tasks),
            noop_false_positives=0,
            oracle_tested=len(tasks) if run_oracle else 0,
            oracle_pass_rate=1.0 if run_oracle and tasks else None,
        )


class _NoopPlaywrightRunner:
    def run_smoke(self, *, base_url: str, routes: Sequence[str]) -> PlaywrightSmokeReport:
        return PlaywrightSmokeReport(ok=True, routes_verified=list(routes), row_counts={r: 1 for r in routes})


def _write_sample_fixture(
    fixture_root: Path,
    *,
    source_id: str,
    source_format: SourceFormat,
    use_numina_schema: bool,
) -> Path:
    fixture_root.mkdir(parents=True, exist_ok=True)
    sample_row: dict[str, Any] = (
        {
            "problem": "What is 6 * 7?",
            "answer": "42",
            "solution": r"\boxed{42}",
            "problem_type": "Algebra",
            "question_type": "math-word-problem",
            "source": "amc",
        }
        if use_numina_schema
        else {
            "task_id": "t1",
            "prompt": f"Clean-room verification task for {source_id}",
            "answer": "42",
            "reference_solution": "42",
        }
    )
    if source_format == SourceFormat.PARQUET:
        LocalObjectStore(fixture_root).write_parquet_immutable("tasks.parquet", [sample_row])
    else:
        (fixture_root / "tasks.jsonl").write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    return fixture_root


@cli.command(name="run-source")
@click.option("--source", "source_id", required=True, help="Source ID to exercise with local fixtures.")
@click.option(
    "--fixture-dir",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local raw fixture directory (if omitted, synthesizes a minimal task fixture).",
)
@click.option(
    "--playwright/--no-playwright",
    default=True,
    show_default=True,
    help="Run real headless Chromium Playwright smoke during compat_probe.",
)
def run_source_cmd(source_id: str, fixture_dir: Path | None, playwright: bool) -> None:
    """Smoke-test one source and its catalog preview with local fixtures and service stubs."""
    db = LocalAtlasDb(":memory:")
    raw_map = all_sources()
    if source_id not in raw_map:
        raise click.ClickException(f"Unknown origin/main source_id: {source_id!r}")

    git_sha = current_git_sha()
    raw_source = raw_map[source_id]
    spec = convert_rl_data_source(raw_source, spec_commit_sha=git_sha)
    spdx_licenses = declaration_license_ids(raw_source)

    use_main_recipe = isinstance(raw_source.config, CurationRecipe)
    use_real_grader = use_main_recipe and (fixture_dir is not None or source_id == "AI-MO:numina_math")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        store = LocalObjectStore(tmp_root / "object_store")
        effective_fixture = (
            fixture_dir
            if fixture_dir is not None
            else _write_sample_fixture(
                tmp_root / "fixture",
                source_id=source_id,
                source_format=spec.converter.source_format,
                use_numina_schema=use_main_recipe and source_id == "AI-MO:numina_math",
            )
        )
        deps = PerSourceDeps(
            storage_root="atlas-preview",
            store=store,
            license_fetcher=StaticLicenseFetcher({spec.upstream.repo: spdx_licenses}),
            upstream_fetcher=LocalDirectoryUpstreamFetcher({spec.upstream.repo: effective_fixture}),
            env_builder=NoopEnvBuilder(),
            runtime_runner=(
                TaskCompendiumControlExecutor(
                    controls_by_source=(
                        {source_id: raw_source.config.controls}
                        if isinstance(raw_source.config, CurationRecipe) and raw_source.config.controls is not None
                        else None
                    )
                )
                if use_real_grader
                else _CleanRoomRuntimeRunner()
            ),
            triage_judge=NoopTriageJudge(),
            qc_judge=NoopQcJudge(),
            decontaminator=LocalSmokeDecontaminator(),
            git_ancestor_fn=lambda a, b: True,
            row_converter=MainRecipeRowConverter({source_id: raw_source}) if use_real_grader else None,
        )

        batch = run_batch_pipeline(
            db=db,
            deps=deps,
            specs=[spec],
            stage_commit_sha=git_sha,
            main_commit_sha=git_sha,
            on_main=True,
        )
        run_id = uuid4()
        snap = run_snapshot_db(
            db=db,
            specs=[spec],
            run_id=run_id,
            iris_job_id=None,
            stage_commit_sha=git_sha,
            main_commit_sha=git_sha,
        )
        load_id = str(snap.output_ref["load_id"])
        probe = run_compat_probe(
            storage_root="atlas-preview",
            db=db,
            store=store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=LocalAtlasServerFactory(db),
            api_prober=HttpApiProber(),
            playwright=HeadlessPlaywrightSmokeRunner() if playwright else _NoopPlaywrightRunner(),
            load_id=load_id,
            run_id=run_id,
            iris_job_id=None,
            stage_commit_sha=git_sha,
        )
        outcome = batch.outcomes[0]
        click.echo(
            json.dumps(
                {
                    "source_id": spec.source_id,
                    "spdx_licenses": list(spdx_licenses),
                    "final_status": outcome.final_status.value,
                    "executed_stages": [s.value for s in outcome.executed_stages],
                    "load_id": load_id,
                    "compat_probe_routes": probe.output_ref["routes_verified"],
                    "rendered_row_counts": probe.output_ref["rendered_row_counts"],
                    "action_list": [asdict(a) for a in batch.action_list],
                    "action_list_text": format_infra_action_list(batch.action_list),
                },
                indent=2,
                sort_keys=True,
            )
        )


@cli.command(name="submit-wave")
@click.option("--job-name", required=True, help="Iris job name for the stage wave.")
@click.option("--description", default=None, help="Optional Iris job description.")
@click.option(
    "--iris-cluster",
    default=DEFAULT_IRIS_CLUSTER,
    show_default=True,
    help="Iris controller cluster that accepts the submission (the federation hub).",
)
@click.option(
    "--target-cluster",
    default=DEFAULT_TARGET_CLUSTER,
    show_default=True,
    help="Federated peer cluster that executes the wave.",
)
@click.option("--cpu", type=float, default=DEFAULT_ATLAS_WAVE_CPU, show_default=True)
@click.option("--memory", default=DEFAULT_ATLAS_WAVE_MEMORY, show_default=True)
@click.option("--disk", default=DEFAULT_ATLAS_WAVE_DISK, show_default=True)
@click.option(
    "-e",
    "--env-vars",
    "env_vars",
    multiple=True,
    type=(str, str),
    help="Set an environment variable for the wave (KEY VALUE). Repeatable.",
)
@click.argument("cmd", nargs=-1, type=click.UNPROCESSED, required=True)
def submit_wave_cmd(
    job_name: str,
    description: str | None,
    iris_cluster: str,
    target_cluster: str,
    cpu: float,
    memory: str,
    disk: str,
    env_vars: tuple[tuple[str, str], ...],
    cmd: tuple[str, ...],
) -> None:
    """Submit an Atlas v2 stage wave with the canonical Daytona/HF launch contract."""
    spec = build_wave_launch_spec(
        job_name=job_name,
        command=cmd,
        target_cluster=target_cluster,
        cpu=cpu,
        memory=memory,
        disk=disk,
        env_vars=dict(env_vars),
        description=description,
    )
    submission = submit_wave_launch(spec, iris_cluster=iris_cluster)
    click.echo(f"job_id: {submission.job_id}")
    if submission.dashboard_url is not None:
        click.echo(f"dashboard_url: {submission.dashboard_url}")


if __name__ == "__main__":
    cli()
