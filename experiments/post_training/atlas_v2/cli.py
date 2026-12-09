# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 CLI commands for status, revocation, spec sync, planning, projection, and clean-room parity."""

import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import click

from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HeadlessPlaywrightSmokeRunner,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
    current_git_sha,
    extract_declaration_spdx_licenses,
    load_origin_main_sources,
)
from experiments.post_training.atlas_v2.clean_room import (
    LIVE_ATLAS_APPLET_ID,
    fetch_live_catalog_reference,
    load_reference_json,
    recreate_catalog_clean_room,
    verify_clean_room_parity,
)
from experiments.post_training.atlas_v2.db import (
    MARINA_DSN_PREFIX,
    POSTGRES_DSN_PREFIXES,
    AtlasDb,
    LocalAtlasDb,
    deprecate_source,
    open_atlas_db,
    revoke_source,
)
from experiments.post_training.atlas_v2.enrichment.cross_source_overlap import compute_cross_source_overlap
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
    DEFAULT_STORAGE_ROOT,
    PER_SOURCE_STAGES,
    ControlMode,
    RLSource,
    RunVerb,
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
    run_source_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher
from experiments.post_training.atlas_v2.stages.decontaminate import (
    SYNTHETIC_LOCAL_SMOKE_CORPUS,
    load_canonical_eval_corpus,
)
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.runtime_check import ControlRunResult
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import LocalObjectStore, ObjectStore
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.sources import all_sources

_open_db = open_atlas_db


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
            },
            sort_keys=True,
        )
    )


def _open_cli_store(storage_root: str) -> ObjectStore:
    if storage_root.startswith("s3://"):
        return S3ObjectStore.for_coreweave()
    if storage_root.startswith("gs://"):
        return S3ObjectStore()
    return LocalObjectStore(Path(storage_root))


def _build_local_source_deps(
    *,
    source_id: str,
    fixture_dir: Path | None,
    store: ObjectStore,
    storage_root: str,
    scratch_dir: Path,
) -> tuple[PerSourceDeps, RLSource]:
    """Build run-source-style deps for a local improve re-run of one real origin/main source."""
    raw_map = all_sources()
    if source_id not in raw_map:
        raise click.ClickException(f"Unknown origin/main source_id: {source_id!r}")
    raw_source = raw_map[source_id]
    git_sha = current_git_sha()
    spec = convert_rl_data_source(raw_source, spec_commit_sha=git_sha)
    use_main_recipe = isinstance(raw_source.config, CurationRecipe)
    use_real_grader = use_main_recipe and (fixture_dir is not None or source_id == "AI-MO:numina_math")
    effective_fixture = (
        fixture_dir
        if fixture_dir is not None
        else _write_sample_fixture(
            scratch_dir / "fixture",
            source_id=source_id,
            source_format=spec.converter.source_format,
            use_numina_schema=use_main_recipe and source_id == "AI-MO:numina_math",
        )
    )
    deps = PerSourceDeps(
        store=store,
        license_fetcher=StaticLicenseFetcher({spec.upstream.repo: extract_declaration_spdx_licenses(raw_source)}),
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
        benchmark_corpus=(
            load_canonical_eval_corpus()
            if storage_root.startswith(("s3://", "gs://", "r2://"))
            else SYNTHETIC_LOCAL_SMOKE_CORPUS
        ),
        git_ancestor_fn=lambda a, b: True,
        row_converter=MainRecipeRowConverter({source_id: raw_source}) if use_real_grader else None,
        storage_root=storage_root,
    )
    return deps, spec


def _improve_local_or_report(
    *,
    db: AtlasDb,
    dsn: str,
    source_id: str,
    fixture_dir: Path | None,
    storage_root: str,
) -> dict[str, Any]:
    """Execute the due improve stages locally (SQLite only) or report them for the next worker pass."""
    if dsn.startswith((*POSTGRES_DSN_PREFIXES, MARINA_DSN_PREFIX)):
        valid = db.get_valid_receipts(source_id)
        due = [s.value for s in PER_SOURCE_STAGES if s not in valid]
        return {"due_stages": due, "executed_stages": [], "note": "next iris-worker pass re-runs the due stages"}
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = _open_cli_store(storage_root)
        deps, spec = _build_local_source_deps(
            source_id=source_id,
            fixture_dir=fixture_dir,
            store=store,
            storage_root=storage_root,
            scratch_dir=Path(tmp_dir),
        )
        outcome = run_source_pipeline(
            db=db,
            deps=deps,
            source=spec,
            verb=RunVerb.IMPROVE,
            stage_commit_sha=current_git_sha(),
            main_commit_sha=current_git_sha(),
            on_main=True,
        )
    return {
        "due_stages": [],
        "executed_stages": [s.value for s in outcome.executed_stages],
        "final_status": outcome.final_status.value,
    }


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
@click.option(
    "--storage-root",
    default=DEFAULT_STORAGE_ROOT,
    show_default=True,
    help="Object storage root holding stage outputs (local execution only).",
)
@click.option(
    "--fixture-dir",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local raw fixture directory for the local re-run.",
)
def improve_cmd(
    dsn: str, source_id: str, from_stage: str, reason: str, storage_root: str, fixture_dir: Path | None
) -> None:
    """Revoke from --from-stage (selective downstream cascade) and re-queue the source through its remaining stages.

    The prior frozen Available load keeps serving until the next release cut. Against a
    PostgreSQL DSN the revocation stands and the due stages are picked up by the next
    iris-worker pass; against a local SQLite DSN the due stages also execute locally.
    """
    db = _open_db(dsn)
    event = revoke_source(
        db, source_id=source_id, stage=StageName(from_stage), reason=reason, revoked_by_stage="atlas-improve"
    )
    improve = _improve_local_or_report(
        db=db, dsn=dsn, source_id=source_id, fixture_dir=fixture_dir, storage_root=storage_root
    )
    click.echo(
        json.dumps(
            {
                "source_id": source_id,
                "revoked_stages": [s.value for s in event.revoked_stages],
                "reasons": event.reasons,
                "demoted_from_available": event.demoted_from_available,
                **improve,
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
    help="Drop-QC approach: stored Stage 7 QC panel verdicts or PR #12956 per-task math grader reply checks.",
)
@click.option(
    "--drop-verdicts",
    default=",".join(DEFAULT_DROP_VERDICTS),
    show_default=True,
    help="Comma-separated QC panel verdicts whose task rows are dropped (used with --approach qc_panel).",
)
@click.option(
    "--apply-improve",
    is_flag=True,
    default=False,
    help="Re-run the due stages 5..9 after pruning (local SQLite DSNs execute; Postgres stays queued).",
)
@click.option(
    "--storage-root",
    default=DEFAULT_STORAGE_ROOT,
    show_default=True,
    help="Object storage root holding the QC panel and tasks.parquet.",
)
@click.option(
    "--fixture-dir",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local raw fixture directory for the --apply-improve re-run.",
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
    apply_improve: bool,
    storage_root: str,
    fixture_dir: Path | None,
    commit_sha: str | None,
) -> None:
    """Prune known-defective task rows via the selected drop-QC approach and hand off to atlas-improve."""
    db = _open_db(dsn)
    store = _open_cli_store(storage_root)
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
    }
    if result.check_failure_counts:
        payload["check_failure_counts"] = result.check_failure_counts
    if apply_improve:
        payload |= _improve_local_or_report(
            db=db, dsn=dsn, source_id=source_id, fixture_dir=fixture_dir, storage_root=storage_root
        )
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
    """Atomically transition a source to Deprecated with a verified replacement and immutable audit event."""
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
    default=DEFAULT_STORAGE_ROOT,
    show_default=True,
    help="Object storage root (s3://... or local directory) holding Stage 4 fingerprints.",
)
@click.option("--exact-threshold", type=float, default=0.5, show_default=True)
@click.option("--jaccard-threshold", type=float, default=0.5, show_default=True)
def enrich_overlap_cmd(dsn: str, storage_root: str, exact_threshold: float, jaccard_threshold: float) -> None:
    """Compute cross-source overlap across Available sources and persist duplicate_groups."""
    db = _open_db(dsn)
    store = _open_cli_store(storage_root)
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
        else fetch_live_catalog_reference(applet_id=applet_id)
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
        else fetch_live_catalog_reference(applet_id=applet_id)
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
@click.option("--source", "source_id", required=True, help="Real origin/main source ID to run end-to-end.")
@click.option("--dsn", default=":memory:", show_default=True, help="Isolated local SQLite path or :memory:.")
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
def run_source_cmd(source_id: str, dsn: str, fixture_dir: Path | None, playwright: bool) -> None:
    """Run one real origin/main RlDataSource end-to-end through Stages 0..9 + snapshot_db + compat_probe."""
    db = _open_local_clean_room_db(dsn)
    raw_map = all_sources()
    if source_id not in raw_map:
        raise click.ClickException(f"Unknown origin/main source_id: {source_id!r}")

    git_sha = current_git_sha()
    raw_source = raw_map[source_id]
    spec = convert_rl_data_source(raw_source, spec_commit_sha=git_sha)
    spdx_licenses = extract_declaration_spdx_licenses(raw_source)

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
            benchmark_corpus=SYNTHETIC_LOCAL_SMOKE_CORPUS,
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


if __name__ == "__main__":
    cli()
