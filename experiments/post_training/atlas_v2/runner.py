# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified per-source runner (`atlas-run`) and global release runner (`atlas-release`)."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    PER_SOURCE_STAGES,
    GroupedActionItem,
    InfraActionItem,
    ReleaseReceipt,
    RevocationEvent,
    RLSource,
    RunContext,
    RunVerb,
    SourceDrift,
    SourceInfraBlock,
    SourceStatus,
    StageName,
    StageReceipt,
    is_blocked_receipt,
)
from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProber,
    EphemeralServerFactory,
    PlaywrightSmokeRunner,
    StaticAssetValidator,
    run_compat_probe,
)
from experiments.post_training.atlas_v2.release.flip_live import LIVE_BASE_HOST, run_flip_live
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.stages.archive import UpstreamFetcher, run_archive
from experiments.post_training.atlas_v2.stages.build_env import (
    BackendStartProber,
    EnvBuilder,
    run_build_env,
)
from experiments.post_training.atlas_v2.stages.commit_db import (
    GitAncestorFn,
    git_is_ancestor,
    run_commit_db,
)
from experiments.post_training.atlas_v2.stages.convert import RowConverter, run_convert
from experiments.post_training.atlas_v2.stages.decontaminate import (
    Decontaminator,
    decontamination_is_current,
    run_decontaminate,
)
from experiments.post_training.atlas_v2.stages.dedup import DEFAULT_DEDUP_VERSION, run_dedup
from experiments.post_training.atlas_v2.stages.env_profiling import SandboxProbe
from experiments.post_training.atlas_v2.stages.license_check import (
    LicenseFetcher,
    run_license_check,
)
from experiments.post_training.atlas_v2.stages.qc_review import QcJudgeClient, run_qc_review
from experiments.post_training.atlas_v2.stages.runtime_check import (
    FailureTriageJudge,
    RuntimeControlRunner,
    run_runtime_check,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import ObjectStore


@dataclass(frozen=True)
class PerSourceDeps:
    """Protocol-injected external boundaries for Stages 1..9."""

    store: ObjectStore
    license_fetcher: LicenseFetcher
    upstream_fetcher: UpstreamFetcher
    env_builder: EnvBuilder
    runtime_runner: RuntimeControlRunner
    triage_judge: FailureTriageJudge
    qc_judge: QcJudgeClient
    decontaminator: Decontaminator
    storage_root: str
    git_ancestor_fn: GitAncestorFn = git_is_ancestor
    row_converter: RowConverter | None = None
    sandbox_probe: SandboxProbe | None = None
    start_prober: BackendStartProber | None = None
    start_probe_concurrency: int = 1
    dedup_version: str = DEFAULT_DEDUP_VERSION


@dataclass(frozen=True)
class ReleaseDeps:
    """Protocol-injected external boundaries for Release Stages 1..3."""

    store: ObjectStore
    asset_validator: StaticAssetValidator
    server_factory: EphemeralServerFactory
    api_prober: ApiProber
    playwright: PlaywrightSmokeRunner
    storage_root: str
    live_base_url: str | None = None


@dataclass(frozen=True)
class SourceRunOutcome:
    source_id: str
    final_status: SourceStatus
    executed_stages: list[StageName]
    receipts: dict[StageName, StageReceipt]
    infra_block: SourceInfraBlock | None = None
    source_drift: SourceDrift | None = None


@dataclass(frozen=True)
class BatchRunOutcome:
    run_id: UUID
    revocations: list[RevocationEvent]
    outcomes: list[SourceRunOutcome]
    action_list: list[GroupedActionItem] = field(default_factory=list)


@dataclass(frozen=True)
class ReleaseRunOutcome:
    run_id: UUID
    load_id: str
    snapshot_receipt: ReleaseReceipt
    compat_probe_receipt: ReleaseReceipt
    flip_live_receipt: ReleaseReceipt


@dataclass
class _ActionGroupAccumulator:
    diagnosis: str
    sources: list[str]
    tasks: int
    uris: list[str]


def group_action_items(items: Sequence[InfraActionItem]) -> list[GroupedActionItem]:
    """Deduplicate and group infra action items by failure signature."""
    grouped: dict[str, _ActionGroupAccumulator] = {}
    for item in items:
        acc = grouped.get(item.signature)
        if acc is None:
            grouped[item.signature] = _ActionGroupAccumulator(
                diagnosis=item.diagnosis,
                sources=[item.source_id],
                tasks=item.affected_task_count,
                uris=[item.evidence_uri] if item.evidence_uri else [],
            )
            continue
        if item.source_id not in acc.sources:
            acc.sources.append(item.source_id)
        acc.tasks += item.affected_task_count
        if item.evidence_uri and item.evidence_uri not in acc.uris:
            acc.uris.append(item.evidence_uri)

    return [
        GroupedActionItem(
            signature=sig,
            diagnosis=acc.diagnosis,
            affected_sources=sorted(acc.sources),
            total_affected_tasks=acc.tasks,
            evidence_uris=sorted(acc.uris),
        )
        for sig, acc in sorted(grouped.items())
    ]


def format_infra_action_list(items: Sequence[GroupedActionItem]) -> str:
    """Render the deduplicated Ingest Infra Action List for terminal output."""
    if not items:
        return "Ingest Infra Action List: (none)"
    lines = ["Ingest Infra Action List:"]
    for idx, item in enumerate(items, start=1):
        sources_str = ", ".join(item.affected_sources)
        uris_str = ", ".join(item.evidence_uris)
        lines.append(
            f"  {idx}. [{item.signature}] {item.diagnosis} | "
            f"pending_sources=[{sources_str}] affected_tasks={item.total_affected_tasks} "
            f"evidence=[{uris_str}]"
        )
    return "\n".join(lines)


def _first_missing_stage(
    valid_receipts: dict[StageName, StageReceipt],
    stages: Sequence[StageName],
) -> StageName | None:
    for stage in stages:
        if stage not in valid_receipts:
            return stage
    return None


def _run_one_stage(
    *,
    db: AtlasDb,
    deps: PerSourceDeps,
    source: RLSource,
    stage: StageName,
    verb: RunVerb,
    ctx: RunContext,
) -> StageReceipt | SourceInfraBlock:
    if stage == StageName.LICENSE_CHECK:
        return run_license_check(
            db=db,
            fetcher=deps.license_fetcher,
            source=source,
            verb=verb,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            on_main=ctx.on_main,
        )
    if stage == StageName.ARCHIVE:
        return run_archive(
            db=db,
            store=deps.store,
            fetcher=deps.upstream_fetcher,
            source=source,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.CONVERT:
        return run_convert(
            db=db,
            store=deps.store,
            source=source,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            row_converter=deps.row_converter,
            sandbox_probe=deps.sandbox_probe,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.DEDUP:
        return run_dedup(
            db=db,
            store=deps.store,
            source_id=source.source_id,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            dedup_version=deps.dedup_version,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.BUILD_ENV:
        return run_build_env(
            db=db,
            store=deps.store,
            builder=deps.env_builder,
            source_id=source.source_id,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            build_mode=source.modes.build_mode,
            storage_root=ctx.storage_root,
            start_prober=deps.start_prober,
            start_probe_concurrency=deps.start_probe_concurrency,
        )
    if stage == StageName.RUNTIME_CHECK:
        return run_runtime_check(
            db=db,
            store=deps.store,
            runner=deps.runtime_runner,
            triage_judge=deps.triage_judge,
            source=source,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.QC_REVIEW:
        return run_qc_review(
            db=db,
            store=deps.store,
            judge=deps.qc_judge,
            source_id=source.source_id,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            qc_tier=source.modes.qc_tier,
            qc_mode=source.modes.qc_mode,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.DECONTAMINATE:
        return run_decontaminate(
            db=db,
            store=deps.store,
            source_id=source.source_id,
            decontaminator=deps.decontaminator,
            run_id=ctx.run_id,
            iris_job_id=ctx.iris_job_id,
            stage_commit_sha=ctx.stage_commit_sha,
            decontam_mode=source.modes.decontam_mode,
            storage_root=ctx.storage_root,
        )
    if stage == StageName.COMMIT_DB:
        return run_commit_db(
            db=db,
            source=source,
            main_commit_sha=ctx.main_commit_sha,
            run_id=ctx.run_id,
            stage_commit_sha=ctx.stage_commit_sha,
            git_ancestor_fn=deps.git_ancestor_fn,
        )
    raise ValueError(f"Unknown stage: {stage}")


def run_source_pipeline(
    *,
    db: AtlasDb,
    deps: PerSourceDeps,
    source: RLSource,
    verb: RunVerb = RunVerb.INGEST,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
    stage_commit_sha: str,
    main_commit_sha: str,
    on_main: bool = True,
    stop_after: StageName = StageName.COMMIT_DB,
) -> SourceRunOutcome:
    """Run the unified single-loop pipeline for one source from its earliest missing valid stage.

    A declaration change revokes every receipt from the source's recorded drift entry stage
    onward, so the loop resumes no later than that stage even when a retained receipt
    survives there; a successful commit_db promotes a ``Drifted`` source back to
    ``Available``.
    """
    ctx = RunContext(
        run_id=run_id or uuid4(),
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
        on_main=on_main,
        storage_root=deps.storage_root,
    )
    stop_idx = PER_SOURCE_STAGES.index(stop_after)
    target_stages = PER_SOURCE_STAGES[: stop_idx + 1]
    executed: list[StageName] = []
    infra_block: SourceInfraBlock | None = None

    while True:
        registry = db.get_registry_row(source.source_id)
        if registry is not None and registry.status == SourceStatus.DEPRECATED:
            break
        valid = db.get_valid_receipts(source.source_id)
        if StageName.DECONTAMINATE in target_stages and (decontam := valid.get(StageName.DECONTAMINATE)):
            if not decontamination_is_current(decontam, deps.decontaminator, source.modes.decontam_mode):
                del valid[StageName.DECONTAMINATE]
                valid.pop(StageName.COMMIT_DB, None)
        if any(is_blocked_receipt(r) for r in valid.values()):
            break

        next_stage = _first_missing_stage(valid, target_stages)
        if next_stage is None:
            break

        result = _run_one_stage(db=db, deps=deps, source=source, stage=next_stage, verb=verb, ctx=ctx)
        executed.append(next_stage)

        if isinstance(result, SourceInfraBlock):
            infra_block = result
            break
        if is_blocked_receipt(result):
            break

    reg = db.get_registry_row(source.source_id)
    final_status = reg.status if reg is not None else SourceStatus.PENDING
    return SourceRunOutcome(
        source_id=source.source_id,
        final_status=final_status,
        executed_stages=executed,
        receipts=db.get_valid_receipts(source.source_id),
        infra_block=infra_block,
        source_drift=reg.source_drift if reg is not None else None,
    )


def run_batch_pipeline(
    *,
    db: AtlasDb,
    deps: PerSourceDeps,
    specs: Sequence[RLSource],
    verb: RunVerb = RunVerb.INGEST,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
    stage_commit_sha: str,
    main_commit_sha: str,
    spec_commit_sha: str | None = None,
    worker_branch: str | None = None,
    on_main: bool = True,
    stop_after: StageName = StageName.COMMIT_DB,
) -> BatchRunOutcome:
    """Execute Stage 0 spec_sync + unified per-source loop + end-of-run Infra Action List."""
    effective_run_id = run_id or uuid4()
    db.set_worker_branch(worker_branch)
    revocations = run_spec_sync(
        db=db,
        specs=specs,
        git_commit_sha=spec_commit_sha or stage_commit_sha,
        on_main=on_main,
    )

    outcomes = [
        run_source_pipeline(
            db=db,
            deps=deps,
            source=source,
            verb=verb,
            run_id=effective_run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            main_commit_sha=main_commit_sha,
            on_main=on_main,
            stop_after=stop_after,
        )
        for source in specs
    ]

    raw_items = db.list_ingest_action_items(effective_run_id)
    action_list = group_action_items(raw_items)
    return BatchRunOutcome(
        run_id=effective_run_id,
        revocations=revocations,
        outcomes=outcomes,
        action_list=action_list,
    )


def run_release_pipeline(
    *,
    db: AtlasDb,
    deps: ReleaseDeps,
    specs: Sequence[RLSource],
    main_commit_sha: str,
    stage_commit_sha: str,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
) -> ReleaseRunOutcome:
    """Execute the global data release pipeline: snapshot_db -> compat_probe -> flip_live."""
    effective_run_id = run_id or uuid4()

    snap = run_snapshot_db(
        db=db,
        specs=specs,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
    )
    load_id = str(snap.output_ref["load_id"])

    probe = run_compat_probe(
        db=db,
        store=deps.store,
        asset_validator=deps.asset_validator,
        server_factory=deps.server_factory,
        api_prober=deps.api_prober,
        playwright=deps.playwright,
        load_id=load_id,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        storage_root=deps.storage_root,
    )

    flip = run_flip_live(
        db=db,
        playwright=deps.playwright,
        load_id=load_id,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        live_base_url=deps.live_base_url or LIVE_BASE_HOST,
        api_prober=deps.api_prober if deps.live_base_url is not None else None,
    )

    return ReleaseRunOutcome(
        run_id=effective_run_id,
        load_id=load_id,
        snapshot_receipt=snap,
        compat_probe_receipt=probe,
        flip_live_receipt=flip,
    )
