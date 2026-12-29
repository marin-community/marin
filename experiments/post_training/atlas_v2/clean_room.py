# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Clean-room Atlas v2 state-machine projection fixture and live catalog schema-parity harness.

Projects recorded source statuses and exclusion claims from the live public Atlas
Marina applet (read-only SELECT) through the Atlas v2 stage-receipt state machine
into an isolated local SQLite DB (never Postgres).
"""

import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.qc_record import QcFinding, require_complete_qc_record

from experiments.post_training.atlas_v2.adapters.source_specs import license_ids_from_tags
from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    ConverterSpec,
    GraderSpec,
    GraderType,
    GroupedActionItem,
    InfraActionItem,
    PrerequisiteMissingError,
    ReleaseStageName,
    RLSource,
    RunVerb,
    SourceFormat,
    SourceStatus,
    StageName,
    UpstreamHost,
    UpstreamPin,
    normalize_qc_result,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import group_action_items
from experiments.post_training.atlas_v2.stages.commit_db import run_commit_db
from experiments.post_training.atlas_v2.stages.license_check import (
    LicenseEvidence,
    run_license_check,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync

# The Atlas stage audit records the hosted reference applet and its m0005 registry migration.
LIVE_ATLAS_APPLET_ID = "c9742a15-fb46-4d56-bc88-aa916351ebd3"
CLEAN_ROOM_EVIDENCE_ROOT = "atlas-replay"
CLEAN_ROOM_COMMIT_SHA = "c1ea400000000000000000000000000000000001"

# Authoritative mapping from every live catalog and Atlas v2 exclusion reason
# to the exact Atlas v2 stage that enforces that gate.
EXCLUSION_REASON_TO_STAGE: dict[str, StageName] = {
    # Stage 1: license_check (license & upstream access eligibility)
    "license-ban": StageName.LICENSE_CHECK,
    "license-missing": StageName.LICENSE_CHECK,
    "third-party-credentials-required": StageName.LICENSE_CHECK,
    # Stage 2: archive (raw delivery & integrity)
    "delivery-contract-missing": StageName.ARCHIVE,
    "archive-integrity-failed": StageName.ARCHIVE,
    # Stage 3: convert (TaskSpec conversion & grading contract)
    "grader-missing": StageName.CONVERT,
    "not-taskspec-converted": StageName.CONVERT,
    "not-rl-task-data": StageName.CONVERT,
    "grading-census-incomplete": StageName.CONVERT,
    "conversion-failed": StageName.CONVERT,
    "converter-format-mismatch": StageName.CONVERT,
    "all-rows-rejected": StageName.CONVERT,
    "empty-source": StageName.CONVERT,
    # Stage 4: dedup (within-source dedup & static population retention)
    "duplicate-of-source": StageName.DEDUP,
    "static-retention-zero": StageName.DEDUP,
    "retained-population-empty": StageName.DEDUP,
    # Stage 5: build_env (execution backend & environment buildability)
    "no-supported-backend": StageName.BUILD_ENV,
    "execution-requirement-missing": StageName.BUILD_ENV,
    "environment-build-failed": StageName.BUILD_ENV,
    "environment-timeout-undersized": StageName.BUILD_ENV,
    "shellbox-admission-failed": StageName.BUILD_ENV,
    "backend-start-failed": StageName.BUILD_ENV,
    # Stage 6: runtime_check (deterministic runtime & oracle controls)
    "grader-defect": StageName.RUNTIME_CHECK,
    "oracle-filtration-retained-zero": StageName.RUNTIME_CHECK,
    "measurement-receipts-incomplete": StageName.RUNTIME_CHECK,
    "grader-broken": StageName.RUNTIME_CHECK,
    "positive-control-failed": StageName.RUNTIME_CHECK,
    # Stage 8: decontaminate (benchmark lexical contamination)
    "contamination-risk": StageName.DECONTAMINATE,
    "lexical-remediation-required": StageName.DECONTAMINATE,
}


@dataclass(frozen=True)
class LiveSourceSnapshot:
    """Typed read-only projection of one source from live atlas_source_registry."""

    source_id: str
    status: SourceStatus
    stage_label: str | None = None
    primary_exclusion_reason: str | None = None
    all_exclusion_reasons: tuple[str, ...] = ()
    pending_reasons: tuple[str, ...] = ()
    replacement_source_id: str | None = None
    upstream_repo: str = ""
    upstream_revision: str = "0" * 40
    converter_module: str | None = None
    intended_use: str = "rl"
    task_count: int = 0
    spdx_licenses: tuple[str, ...] = ("Apache-2.0",)
    grader_type: str | None = None
    shared_vs_separate_grader: str | None = None
    grading_environment: dict[str, Any] | None = None
    qc_verdict: str | None = None
    qc_issue_rate: float | None = None
    qc_panel_uri: str | None = None
    qc_panel_sha256: str | None = None
    qc_reviewed: int | None = None
    qc_issue_count: int | None = None
    qc_findings: tuple[QcFinding, ...] = ()
    qc_judge_spec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "status": self.status.value,
            "all_exclusion_reasons": list(self.all_exclusion_reasons),
            "pending_reasons": list(self.pending_reasons),
            "spdx_licenses": list(self.spdx_licenses),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LiveSourceSnapshot":
        return cls(
            source_id=str(raw["source_id"]),
            status=SourceStatus(raw["status"]),
            stage_label=raw.get("stage_label"),
            primary_exclusion_reason=raw.get("primary_exclusion_reason"),
            all_exclusion_reasons=tuple(raw.get("all_exclusion_reasons") or ()),
            pending_reasons=tuple(raw.get("pending_reasons") or ()),
            replacement_source_id=raw.get("replacement_source_id"),
            upstream_repo=str(raw.get("upstream_repo") or raw["source_id"]),
            upstream_revision=str(raw.get("upstream_revision") or ("0" * 40)),
            converter_module=raw.get("converter_module"),
            intended_use=str(raw.get("intended_use") or "rl"),
            task_count=int(raw.get("task_count") or 0),
            spdx_licenses=tuple(raw.get("spdx_licenses") or ("Apache-2.0",)),
            grader_type=raw.get("grader_type"),
            shared_vs_separate_grader=raw.get("shared_vs_separate_grader"),
            grading_environment=(
                dict(raw["grading_environment"]) if isinstance(raw.get("grading_environment"), dict) else None
            ),
            qc_verdict=raw.get("qc_verdict"),
            qc_issue_rate=raw.get("qc_issue_rate"),
            qc_panel_uri=raw.get("qc_panel_uri"),
            qc_panel_sha256=raw.get("qc_panel_sha256"),
            qc_reviewed=raw.get("qc_reviewed"),
            qc_issue_count=raw.get("qc_issue_count"),
            qc_findings=tuple(QcFinding.from_row(finding) for finding in raw.get("qc_findings") or ()),
            qc_judge_spec=raw.get("qc_judge_spec"),
        )


@dataclass(frozen=True)
class CleanRoomSummary:
    run_id: UUID
    load_id: str
    total_sources: int
    status_counts: dict[str, int]
    excluded_by_stage: dict[str, int]
    excluded_by_reason: dict[str, int]
    pending_by_hold_stage: dict[str, int]
    action_list: list[GroupedActionItem]
    elapsed_seconds: float


@dataclass(frozen=True)
class ParityReport:
    ok: bool
    total_live: int
    total_recreated: int
    live_status_counts: dict[str, int]
    recreated_status_counts: dict[str, int]
    excluded_reason_counts: dict[str, int]
    mismatches: list[str] = field(default_factory=list)
    invariant_errors: list[str] = field(default_factory=list)


def resolve_exclusion_stage(reason: str) -> StageName:
    """Map an exclusion reason to the exact Atlas v2 stage that produces it."""
    stage = EXCLUSION_REASON_TO_STAGE.get(reason)
    if stage is None:
        raise ValueError(f"Unmapped exclusion_reason: {reason!r}")
    return stage


def resolve_pending_hold_stage(snapshot: LiveSourceSnapshot) -> StageName | None:
    """Determine which Atlas v2 stage holds a Pending source.

    Returns None when the source is queued for intake (0 stage receipts).
    """
    if snapshot.stage_label == "Intake queued":
        return None
    if "build-route-unrecorded" in snapshot.pending_reasons:
        return StageName.BUILD_ENV
    return StageName.RUNTIME_CHECK


def _extract_spdx_from_tags(tags: Any) -> tuple[str, ...]:
    if not isinstance(tags, list):
        return ("Apache-2.0",)
    found = license_ids_from_tags(tags)
    return found if found else ("Apache-2.0",)


def _map_grader_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    aliases = {"verifyit": "rule_based", "script": "unit_test", "none": "no_grader"}
    value = aliases.get(value, value)
    if value in {*(grader.value for grader in GraderType), "mixed"}:
        return value
    return None


def fetch_live_catalog_reference(
    *,
    marina_url: str | None = None,
    applet_id: str = LIVE_ATLAS_APPLET_ID,
) -> list[LiveSourceSnapshot]:
    """Read-only SELECT of all sources from live Atlas Postgres via Marina."""
    # Optional dependency: marina-client is installed in live-catalog environments, not minimal unit-test images.
    from marina.client import DEFAULT_MARINA_URL, applet_query  # noqa: PLC0415

    query = applet_query(marina_url or DEFAULT_MARINA_URL, applet_id)
    result = query(
        """
        SELECT source_id,
               status,
               stage,
               upstream_repo,
               upstream_revision,
               converter_module,
               intended_use,
               replacement_source_id,
               exclusion_claims,
               pending_claims,
               metadata->'declaration'->>'task_count' AS task_count,
               metadata->'declaration'->'tags' AS tags,
               metadata->'declaration'->>'grader_type' AS grader_type,
               metadata->'declaration'->>'shared_vs_separate_grader' AS shared_vs_separate_grader,
               metadata->'declaration'->'grading_environment' AS grading_environment,
               metadata->'declaration'->'independent_qc'->>'verdict' AS qc_verdict,
               metadata->'declaration'->'independent_qc'->'issue_rate' AS qc_issue_rate,
               metadata->'declaration'->'independent_qc'->>'panel_uri' AS qc_panel_uri,
               metadata->'declaration'->'independent_qc'->>'panel_sha256' AS qc_panel_sha256,
               metadata->'declaration'->'quality_result'->>'reviewed' AS qc_reviewed,
               metadata->'declaration'->'quality_result'->>'issue_count' AS qc_issue_count,
               metadata->'declaration'->'quality_result'->'issues' AS qc_findings,
               metadata->'declaration'->'independent_qc'->'reviewer'->>'spec_id' AS qc_judge_spec
        FROM atlas_source_registry
        ORDER BY source_id ASC
        """,
        {},
    )
    snapshots: list[LiveSourceSnapshot] = []
    for row in result["rows"]:
        excl_claims = row.get("exclusion_claims") or []
        excl_reasons = [str(c["reason"]) for c in excl_claims if isinstance(c, dict) and c.get("reason")]
        pend_claims = row.get("pending_claims") or []
        pend_reasons = [str(c["reason"]) for c in pend_claims if isinstance(c, dict) and c.get("reason")]
        raw_tc = row.get("task_count")
        task_count = int(raw_tc) if raw_tc is not None and str(raw_tc).isdigit() else 0
        raw_grading_env = row.get("grading_environment")
        snapshots.append(
            LiveSourceSnapshot(
                source_id=str(row["source_id"]),
                status=SourceStatus(row["status"]),
                stage_label=row.get("stage"),
                primary_exclusion_reason=excl_reasons[0] if excl_reasons else None,
                all_exclusion_reasons=tuple(dict.fromkeys(excl_reasons)),
                pending_reasons=tuple(dict.fromkeys(pend_reasons)),
                replacement_source_id=row.get("replacement_source_id"),
                upstream_repo=str(row.get("upstream_repo") or row["source_id"]),
                upstream_revision=str(row.get("upstream_revision") or ("0" * 40)),
                converter_module=row.get("converter_module"),
                intended_use=str(row.get("intended_use") or "rl"),
                task_count=task_count,
                spdx_licenses=_extract_spdx_from_tags(row.get("tags")),
                grader_type=row.get("grader_type"),
                shared_vs_separate_grader=row.get("shared_vs_separate_grader"),
                grading_environment=dict(raw_grading_env) if isinstance(raw_grading_env, dict) else None,
                qc_verdict=row.get("qc_verdict"),
                qc_issue_rate=row.get("qc_issue_rate"),
                qc_panel_uri=row.get("qc_panel_uri"),
                qc_panel_sha256=row.get("qc_panel_sha256"),
                qc_reviewed=int(row["qc_reviewed"]) if row.get("qc_reviewed") is not None else None,
                qc_issue_count=int(row["qc_issue_count"]) if row.get("qc_issue_count") is not None else None,
                qc_findings=tuple(
                    QcFinding.from_row(finding) for finding in row.get("qc_findings") or () if isinstance(finding, dict)
                ),
                qc_judge_spec=row.get("qc_judge_spec"),
            )
        )
    return snapshots


def load_reference_json(path: Path) -> list[LiveSourceSnapshot]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [LiveSourceSnapshot.from_dict(item) for item in raw]


def _snapshot_to_rlsource(snapshot: LiveSourceSnapshot, commit_sha: str) -> RLSource:
    grader_type = _map_grader_type(snapshot.grader_type)
    return RLSource(
        source_id=snapshot.source_id,
        upstream=UpstreamPin(
            host=UpstreamHost.HF,
            repo=snapshot.upstream_repo or snapshot.source_id,
            revision=snapshot.upstream_revision or ("0" * 40),
        ),
        converter=ConverterSpec(
            name=snapshot.converter_module or "clean_room_converter",
            source_format=SourceFormat.PARQUET,
            version="v49-parity",
        ),
        grader=GraderSpec(
            name=snapshot.grader_type or "unrecorded",
            grader_type=(
                GraderType(grader_type) if grader_type is not None and grader_type != "mixed" else GraderType.NO_GRADER
            ),
            version="v49-parity",
        ),
        spec_commit_sha=commit_sha,
        intended_use=snapshot.intended_use or "rl",
    )


class _CleanRoomLicenseFetcher:
    """Projects recorded Stage 1 license outcome through real evaluate_license_policy."""

    def __init__(self, snapshot: LiveSourceSnapshot) -> None:
        self._snapshot = snapshot

    def fetch(self, upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence:
        reason = self._snapshot.primary_exclusion_reason
        if self._snapshot.status == SourceStatus.EXCLUDED and reason == "license-ban":
            spdx: tuple[str, ...] = ("CC-BY-NC-4.0",)
        elif self._snapshot.status == SourceStatus.EXCLUDED and reason == "license-missing":
            spdx = ()
        else:
            # Permitted SPDX license for all non-license-excluded sources
            spdx = ("Apache-2.0",)
        return LicenseEvidence(
            spdx_ids=spdx,
            evidence_uri=f"clean-room://{upstream.repo}@{upstream.revision}/LICENSE",
            raw_metadata={"source_id": self._snapshot.source_id},
        )


def _qc_review_output(snapshot: LiveSourceSnapshot) -> dict[str, Any]:
    """The Stage 7 receipt a recorded snapshot replays, carrying its full QC record."""
    return {
        "disposition": "pass",
        "verdict": snapshot.qc_verdict,
        "qc_result": normalize_qc_result(snapshot.qc_verdict) if snapshot.qc_verdict else None,
        "issue_rate": snapshot.qc_issue_rate,
        "panel_uri": snapshot.qc_panel_uri,
        "panel_sha256": snapshot.qc_panel_sha256,
        "reviewed": snapshot.qc_reviewed,
        "issue_count": snapshot.qc_issue_count,
        "findings": [finding.to_dict() for finding in snapshot.qc_findings],
        "judge_spec": snapshot.qc_judge_spec,
        "dropped_task_ids": [],
    }


def _commit_clean_room_stage_receipt(
    *,
    db: AtlasDb,
    source: RLSource,
    snapshot: LiveSourceSnapshot,
    stage: StageName,
    run_id: UUID,
    stage_commit_sha: str,
    fail_reason: str | None = None,
) -> None:
    """Acquire exclusive lock, commit a valid stage receipt (pass or fail), and release lock."""
    lock = db.acquire_source_lock(
        source_id=source.source_id,
        stage=stage,
        run_id=run_id,
        iris_job_id=None,
        ttl=120,
    )
    try:
        sid_slug = slug(source.source_id)
        rev = source.upstream.revision
        if fail_reason is not None:
            output_ref: dict[str, Any] = {
                "disposition": "failed",
                "exclusion_reason": fail_reason,
                "clean_room_projection": True,
            }
            with db.transaction() as tx:
                tx.insert_stage_receipt(
                    source_id=source.source_id,
                    stage=stage,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={"source_id": source.source_id, "stage": stage.value},
                    output_ref=output_ref,
                )
                tx.set_source_status(
                    source.source_id,
                    SourceStatus.EXCLUDED,
                    exclusion_reason=fail_reason,
                )
                tx.release_source_lock(lock)
            return

        root = StoragePath.parse(CLEAN_ROOM_EVIDENCE_ROOT)
        tasks_uri = str(root / "deduped" / sid_slug / rev[:12] / "tasks.parquet")
        tasks_sha = sha256_json({"source_id": source.source_id, "rev": rev, "tasks": snapshot.task_count})
        output_by_stage: dict[StageName, dict[str, Any]] = {
            StageName.ARCHIVE: {
                "disposition": "pass",
                "resolved_revision": rev,
                "manifest_uri": str(root / "raw" / sid_slug / rev / "manifest.json"),
                "manifest_sha256": sha256_json({"manifest": source.source_id, "rev": rev}),
            },
            StageName.CONVERT: {
                "disposition": "pass",
                "converted_uri": str(root / "converted" / sid_slug / "converted.parquet"),
                "converted_sha256": sha256_json({"converted": source.source_id, "rev": rev}),
                "converted_rows": snapshot.task_count,
            },
            StageName.DEDUP: {
                "disposition": "pass",
                "tasks_uri": tasks_uri,
                "tasks_sha256": tasks_sha,
                "unique_tasks": snapshot.task_count,
                "grader_type": _map_grader_type(snapshot.grader_type),
                "shared_vs_separate_grader": snapshot.shared_vs_separate_grader,
                "grading_environment": snapshot.grading_environment,
                "has_oracle": False,
                "assigned_backend": "local",
            },
            StageName.BUILD_ENV: {
                "disposition": "pass",
                "kind": "clean_room",
                "dropped_task_ids": [],
                "retained_tasks": snapshot.task_count,
            },
            StageName.RUNTIME_CHECK: {
                "disposition": "pass",
                "dropped_task_ids": [],
                "oracle_status": "not_available",
            },
            StageName.QC_REVIEW: _qc_review_output(snapshot),
            StageName.DECONTAMINATE: {
                "disposition": "pass",
                "contamination_status": "NO ISSUES",
                "retained_tasks": snapshot.task_count,
                "remediated_uri": None,
                "remediated_sha256": None,
            },
        }
        with db.transaction() as tx:
            tx.insert_stage_receipt(
                source_id=source.source_id,
                stage=stage,
                stage_commit_sha=stage_commit_sha,
                input_pin={"source_id": source.source_id, "stage": stage.value},
                output_ref=output_by_stage[stage],
            )
            tx.release_source_lock(lock)
    except Exception:
        db.release_source_lock(lock)
        raise


def _replay_one_source(
    *,
    db: AtlasDb,
    source: RLSource,
    snapshot: LiveSourceSnapshot,
    run_id: UUID,
    stage_commit_sha: str,
    main_commit_sha: str,
) -> tuple[StageName | None, StageName | None]:
    """Replay one source through Stages 1..9.

    Returns (excluded_stage, pending_hold_stage).
    """
    # Pending: Intake queued -> register Pending with 0 stage receipts.
    if snapshot.status == SourceStatus.PENDING and resolve_pending_hold_stage(snapshot) is None:
        with db.transaction() as tx:
            tx.upsert_registry_status(
                source_id=source.source_id,
                status=SourceStatus.PENDING,
                upstream=source.upstream,
                digests=source.component_digests(),
                spec_commit_sha=source.spec_commit_sha,
                on_main=True,
            )
        return None, None

    excluded_stage: StageName | None = None
    if snapshot.status == SourceStatus.EXCLUDED:
        if not snapshot.primary_exclusion_reason:
            raise ValueError(f"Excluded source {snapshot.source_id} missing primary_exclusion_reason")
        excluded_stage = resolve_exclusion_stage(snapshot.primary_exclusion_reason)

    pending_hold: StageName | None = None
    if snapshot.status == SourceStatus.PENDING:
        pending_hold = resolve_pending_hold_stage(snapshot)

    # Stage 1: real run_license_check (except third-party-credentials-required, which is a
    # Stage 1 access-eligibility exclusion reason not mapped to SPDX ban/missing).
    if (
        excluded_stage == StageName.LICENSE_CHECK
        and snapshot.primary_exclusion_reason == "third-party-credentials-required"
    ):
        with db.transaction() as tx:
            tx.upsert_registry_status(
                source_id=source.source_id,
                status=SourceStatus.PENDING,
                upstream=source.upstream,
                digests=source.component_digests(),
                spec_commit_sha=source.spec_commit_sha,
                on_main=True,
            )
        _commit_clean_room_stage_receipt(
            db=db,
            source=source,
            snapshot=snapshot,
            stage=StageName.LICENSE_CHECK,
            run_id=run_id,
            stage_commit_sha=stage_commit_sha,
            fail_reason="third-party-credentials-required",
        )
        return StageName.LICENSE_CHECK, None

    lic_receipt = run_license_check(
        db=db,
        fetcher=_CleanRoomLicenseFetcher(snapshot),
        source=source,
        verb=RunVerb.INGEST,
        run_id=run_id,
        iris_job_id=None,
        stage_commit_sha=stage_commit_sha,
        on_main=True,
    )
    if lic_receipt.output_ref.get("disposition") != "permit":
        return StageName.LICENSE_CHECK, None

    # Stages 2..8
    for stage in PER_SOURCE_STAGES[1:-1]:
        if excluded_stage == stage:
            _commit_clean_room_stage_receipt(
                db=db,
                source=source,
                snapshot=snapshot,
                stage=stage,
                run_id=run_id,
                stage_commit_sha=stage_commit_sha,
                fail_reason=snapshot.primary_exclusion_reason,
            )
            return stage, None

        if pending_hold == stage:
            if stage == StageName.RUNTIME_CHECK:
                sig = snapshot.pending_reasons[0] if snapshot.pending_reasons else "measurements-pending"
                evidence_uri = str(
                    StoragePath.parse(CLEAN_ROOM_EVIDENCE_ROOT) / "runtime" / slug(source.source_id) / f"{run_id}.json"
                )
                evidence_sha = sha256_json({"source_id": source.source_id, "sig": sig})
                with db.transaction() as tx:
                    tx.record_ingest_action_items(
                        run_id=run_id,
                        source_id=source.source_id,
                        stage=StageName.RUNTIME_CHECK,
                        items=[
                            InfraActionItem(
                                signature=sig,
                                diagnosis=f"Live v49 pending hold ({snapshot.stage_label or sig})",
                                affected_task_count=snapshot.task_count,
                            )
                        ],
                        evidence_uri=evidence_uri,
                        evidence_sha256=evidence_sha,
                    )
                    tx.set_source_status(source.source_id, SourceStatus.PENDING)
            return None, stage

        _commit_clean_room_stage_receipt(
            db=db,
            source=source,
            snapshot=snapshot,
            stage=stage,
            run_id=run_id,
            stage_commit_sha=stage_commit_sha,
        )

    # Stage 9: real run_commit_db -> Available
    run_commit_db(
        db=db,
        source=source,
        main_commit_sha=main_commit_sha,
        run_id=run_id,
        stage_commit_sha=stage_commit_sha,
        git_ancestor_fn=lambda a, b: True,
    )

    # Deprecated sources were previously admitted and then superseded by a replacement source.
    if snapshot.status == SourceStatus.DEPRECATED:
        with db.transaction() as tx:
            tx.set_source_status(
                source.source_id,
                SourceStatus.DEPRECATED,
                replacement_source_id=snapshot.replacement_source_id,
            )

    return None, None


def recreate_catalog_clean_room(
    *,
    db: AtlasDb,
    snapshots: Sequence[LiveSourceSnapshot],
    main_commit_sha: str = CLEAN_ROOM_COMMIT_SHA,
    stage_commit_sha: str = CLEAN_ROOM_COMMIT_SHA,
    run_id: UUID | None = None,
) -> CleanRoomSummary:
    """Replay recorded sources into a local catalog and freeze the resulting load."""
    for snapshot in snapshots:
        if snapshot.status != SourceStatus.AVAILABLE:
            continue
        if _map_grader_type(snapshot.grader_type) is None or snapshot.shared_vs_separate_grader not in {
            "shared",
            "separate",
            "none",
        }:
            raise PrerequisiteMissingError(f"{snapshot.source_id}: replay requires recorded grader metadata")
        try:
            normalize_qc_result(snapshot.qc_verdict)
        except ValueError as error:
            raise PrerequisiteMissingError(f"{snapshot.source_id}: replay requires a recorded QC verdict") from error
        rate = snapshot.qc_issue_rate
        if (
            isinstance(rate, bool)
            or not isinstance(rate, int | float)
            or not 0 <= rate <= 1
            or not isinstance(snapshot.qc_panel_uri, str)
            or not snapshot.qc_panel_uri
            or not isinstance(snapshot.qc_panel_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", snapshot.qc_panel_sha256)
        ):
            raise PrerequisiteMissingError(f"{snapshot.source_id}: replay requires a QC issue rate and pinned panel")
        require_complete_qc_record(_qc_review_output(snapshot), source_id=snapshot.source_id)

    started = time.perf_counter()
    effective_run_id = run_id or uuid4()

    specs = [_snapshot_to_rlsource(s, main_commit_sha) for s in snapshots]
    run_spec_sync(db=db, specs=specs, git_commit_sha=main_commit_sha, on_main=True)

    excluded_by_stage: Counter[str] = Counter()
    excluded_by_reason: Counter[str] = Counter()
    pending_by_hold: Counter[str] = Counter()

    for source, snapshot in zip(specs, snapshots, strict=True):
        excl_stage, pend_stage = _replay_one_source(
            db=db,
            source=source,
            snapshot=snapshot,
            run_id=effective_run_id,
            stage_commit_sha=stage_commit_sha,
            main_commit_sha=main_commit_sha,
        )
        if excl_stage is not None:
            excluded_by_stage[excl_stage.value] += 1
            if snapshot.primary_exclusion_reason:
                excluded_by_reason[snapshot.primary_exclusion_reason] += 1
        if snapshot.status == SourceStatus.PENDING:
            pending_by_hold[pend_stage.value if pend_stage is not None else "intake_queued"] += 1

    # Release Stage 1: real snapshot_db freezing all sources into a deterministic load_id
    snap_receipt = run_snapshot_db(
        db=db,
        specs=specs,
        run_id=effective_run_id,
        iris_job_id=None,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
    )
    elapsed = time.perf_counter() - started

    rows = db.list_registry_rows()
    status_counts = dict(sorted(Counter(r.status.value for r in rows).items()))
    action_list = group_action_items(db.list_ingest_action_items(effective_run_id))

    return CleanRoomSummary(
        run_id=effective_run_id,
        load_id=str(snap_receipt.output_ref["load_id"]),
        total_sources=len(rows),
        status_counts=status_counts,
        excluded_by_stage=dict(sorted(excluded_by_stage.items())),
        excluded_by_reason=dict(sorted(excluded_by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        pending_by_hold_stage=dict(sorted(pending_by_hold.items())),
        action_list=action_list,
        elapsed_seconds=elapsed,
    )


def _audit_source_receipts(
    db: AtlasDb,
    *,
    sid: str,
    live: LiveSourceSnapshot,
    rec_status: SourceStatus,
) -> list[str]:
    """Verify per-source stage receipt invariants for Available, Excluded, and Pending sources."""
    errors: list[str] = []
    receipts = db.get_valid_receipts(sid)
    if rec_status == SourceStatus.AVAILABLE:
        missing_stages = [s.value for s in PER_SOURCE_STAGES if s not in receipts]
        if missing_stages:
            errors.append(f"{sid} (Available) missing valid receipts: {missing_stages}")
    elif rec_status == SourceStatus.EXCLUDED:
        if live.primary_exclusion_reason is not None:
            expected_stage = resolve_exclusion_stage(live.primary_exclusion_reason)
            if expected_stage not in receipts:
                errors.append(f"{sid} (Excluded) missing failing receipt at {expected_stage.value}")
            else:
                disp = receipts[expected_stage].output_ref.get("disposition")
                if disp not in ("ban", "unresolved", "failed"):
                    errors.append(f"{sid} (Excluded) receipt at {expected_stage.value} has disposition={disp!r}")
            stage_idx = PER_SOURCE_STAGES.index(expected_stage)
            downstream_present = [s.value for s in PER_SOURCE_STAGES[stage_idx + 1 :] if s in receipts]
            if downstream_present:
                errors.append(
                    f"{sid} (Excluded at {expected_stage.value}) has unexpected downstream receipts: "
                    f"{downstream_present}"
                )
    elif rec_status == SourceStatus.PENDING:
        if StageName.COMMIT_DB in receipts:
            errors.append(f"{sid} (Pending) must not have a valid commit_db receipt")
    return errors


def _audit_snapshot_counts(
    db: AtlasDb,
    *,
    load_id: str,
) -> list[str]:
    """Verify snapshot_db receipt counts match the registry minus the sources a group folds."""
    rows = db.list_registry_rows()
    rec_counts = Counter(row.status.value for row in rows)
    folded = {member.source_id for member in db.list_overlap_group_members() if member.parent_source_id is not None}
    expected = {
        "available_sources": (
            rec_counts[SourceStatus.AVAILABLE.value]
            - sum(1 for row in rows if row.source_id in folded and row.status == SourceStatus.AVAILABLE)
        ),
        "pending_sources": rec_counts[SourceStatus.PENDING.value],
        "excluded_sources": rec_counts[SourceStatus.EXCLUDED.value],
        "deprecated_sources": rec_counts[SourceStatus.DEPRECATED.value],
    }
    errors: list[str] = []
    snap_receipt = db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.SNAPSHOT_DB)
    if snap_receipt is None:
        errors.append(f"missing valid snapshot_db receipt for load_id={load_id}")
        return errors
    out = snap_receipt.output_ref
    for key, count in expected.items():
        if int(out.get(key, -1)) != count:
            errors.append(f"snapshot_db {key}={out.get(key)} != registry count={count}")
    return errors


def verify_clean_room_parity(
    *,
    db: AtlasDb,
    reference: Sequence[LiveSourceSnapshot],
    load_id: str,
) -> ParityReport:
    """Verify 100% status/exclusion parity against live Atlas and audit all Atlas v2 invariants."""
    live_by_id = {s.source_id: s for s in reference}
    recreated_rows = db.list_registry_rows()
    rec_by_id = {r.source_id: r for r in recreated_rows}

    mismatches: list[str] = []
    invariant_errors: list[str] = []

    missing_ids = sorted(set(live_by_id) - set(rec_by_id))
    extra_ids = sorted(set(rec_by_id) - set(live_by_id))
    if missing_ids:
        mismatches.append(f"missing sources in clean-room DB: {missing_ids[:10]}")
    if extra_ids:
        mismatches.append(f"extra sources in clean-room DB: {extra_ids[:10]}")

    for sid, live in sorted(live_by_id.items()):
        rec = rec_by_id.get(sid)
        if rec is None:
            continue
        if rec.status != live.status:
            mismatches.append(f"{sid}: status live={live.status.value} vs recreated={rec.status.value}")
        if live.status == SourceStatus.EXCLUDED and rec.exclusion_reason != live.primary_exclusion_reason:
            mismatches.append(
                f"{sid}: exclusion_reason live={live.primary_exclusion_reason!r} "
                f"vs recreated={rec.exclusion_reason!r}"
            )
        if live.status == SourceStatus.DEPRECATED and rec.replacement_source_id != live.replacement_source_id:
            mismatches.append(
                f"{sid}: replacement_source_id live={live.replacement_source_id!r} "
                f"vs recreated={rec.replacement_source_id!r}"
            )
        invariant_errors.extend(_audit_source_receipts(db, sid=sid, live=live, rec_status=rec.status))

    src_locks, rel_locks = db.count_active_locks()
    if src_locks != 0 or rel_locks != 0:
        invariant_errors.append(f"dangling locks remaining: source_locks={src_locks}, release_locks={rel_locks}")

    invariant_errors.extend(_audit_snapshot_counts(db, load_id=load_id))

    live_status_counts = dict(sorted(Counter(s.status.value for s in reference).items()))
    recreated_status_counts = dict(sorted(Counter(r.status.value for r in recreated_rows).items()))
    excluded_reason_counts = dict(
        sorted(
            Counter(r.exclusion_reason or "<none>" for r in recreated_rows if r.status == SourceStatus.EXCLUDED).items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
    )

    return ParityReport(
        ok=not mismatches and not invariant_errors,
        total_live=len(reference),
        total_recreated=len(recreated_rows),
        live_status_counts=live_status_counts,
        recreated_status_counts=recreated_status_counts,
        excluded_reason_counts=excluded_reason_counts,
        mismatches=mismatches,
        invariant_errors=invariant_errors,
    )
