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
    PendingInfraBlock,
    ReleaseReceipt,
    RevocationEvent,
    RLSource,
    RunVerb,
    SourceStatus,
    StageName,
    StageReceipt,
)
from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProber,
    EphemeralServerFactory,
    PlaywrightSmokeRunner,
    StaticAssetValidator,
    run_compat_probe,
)
from experiments.post_training.atlas_v2.release.flip_live import MarinaClient, run_flip_live
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.stages.archive import UpstreamFetcher, run_archive
from experiments.post_training.atlas_v2.stages.build_env import EnvBuilder, run_build_env
from experiments.post_training.atlas_v2.stages.commit_db import (
    GitAncestorFn,
    git_is_ancestor,
    run_commit_db,
)
from experiments.post_training.atlas_v2.stages.convert import run_convert
from experiments.post_training.atlas_v2.stages.decontaminate import (
    BenchmarkCorpusPin,
    run_decontaminate,
)
from experiments.post_training.atlas_v2.stages.dedup import DEFAULT_DEDUP_VERSION, run_dedup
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
    benchmark_corpus: BenchmarkCorpusPin
    git_ancestor_fn: GitAncestorFn = git_is_ancestor
    dedup_version: str = DEFAULT_DEDUP_VERSION
    push_ghcr: bool = False


@dataclass(frozen=True)
class ReleaseDeps:
    """Protocol-injected external boundaries for Release Stages 1..3."""

    store: ObjectStore
    asset_validator: StaticAssetValidator
    server_factory: EphemeralServerFactory
    api_prober: ApiProber
    playwright: PlaywrightSmokeRunner
    marina: MarinaClient


@dataclass(frozen=True)
class SourceRunOutcome:
    source_id: str
    final_status: SourceStatus
    executed_stages: list[StageName]
    receipts: dict[StageName, StageReceipt]
    infra_block: PendingInfraBlock | None = None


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


def group_action_items(items: Sequence[InfraActionItem]) -> list[GroupedActionItem]:
    """Deduplicate and group infra action items by failure signature."""
    grouped: dict[str, dict[str, object]] = {}
    for item in items:
        entry = grouped.get(item.signature)
        if entry is None:
            grouped[item.signature] = {
                "diagnosis": item.diagnosis,
                "sources": [item.source_id],
                "tasks": item.affected_task_count,
                "uris": [item.evidence_uri] if item.evidence_uri else [],
            }
            continue
        sources = entry["sources"]
        assert isinstance(sources, list)
        if item.source_id not in sources:
            sources.append(item.source_id)
        entry["tasks"] = int(entry["tasks"]) + item.affected_task_count  # type: ignore[arg-type]
        uris = entry["uris"]
        assert isinstance(uris, list)
        if item.evidence_uri and item.evidence_uri not in uris:
            uris.append(item.evidence_uri)

    return [
        GroupedActionItem(
            signature=sig,
            diagnosis=str(data["diagnosis"]),
            affected_sources=sorted(data["sources"]),  # type: ignore[arg-type]
            total_affected_tasks=int(data["tasks"]),  # type: ignore[arg-type]
            evidence_uris=sorted(data["uris"]),  # type: ignore[arg-type]
        )
        for sig, data in sorted(grouped.items())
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


def _is_non_passing(receipt: StageReceipt) -> bool:
    return receipt.output_ref.get("disposition") in ("ban", "unresolved", "failed")


def _run_one_stage(
    *,
    db: AtlasDb,
    deps: PerSourceDeps,
    source: RLSource,
    stage: StageName,
    verb: RunVerb,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    main_commit_sha: str,
    on_main: bool,
) -> StageReceipt | PendingInfraBlock:
    if stage == StageName.LICENSE_CHECK:
        return run_license_check(
            db=db,
            fetcher=deps.license_fetcher,
            source=source,
            verb=verb,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            on_main=on_main,
        )
    if stage == StageName.ARCHIVE:
        return run_archive(
            db=db,
            store=deps.store,
            fetcher=deps.upstream_fetcher,
            source=source,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
        )
    if stage == StageName.CONVERT:
        return run_convert(
            db=db,
            store=deps.store,
            source=source,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
        )
    if stage == StageName.DEDUP:
        return run_dedup(
            db=db,
            store=deps.store,
            source_id=source.source_id,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            dedup_version=deps.dedup_version,
        )
    if stage == StageName.BUILD_ENV:
        return run_build_env(
            db=db,
            store=deps.store,
            builder=deps.env_builder,
            source_id=source.source_id,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            build_mode=source.modes.build_mode,
            push_ghcr=deps.push_ghcr,
        )
    if stage == StageName.RUNTIME_CHECK:
        return run_runtime_check(
            db=db,
            store=deps.store,
            runner=deps.runtime_runner,
            triage_judge=deps.triage_judge,
            source=source,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            runtime_mode=source.modes.runtime_mode,
        )
    if stage == StageName.QC_REVIEW:
        return run_qc_review(
            db=db,
            store=deps.store,
            judge=deps.qc_judge,
            source_id=source.source_id,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            qc_tier=source.modes.qc_tier,
            qc_mode=source.modes.qc_mode,
        )
    if stage == StageName.DECONTAMINATE:
        return run_decontaminate(
            db=db,
            store=deps.store,
            source_id=source.source_id,
            benchmark_corpus=deps.benchmark_corpus,
            run_id=run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            decontam_mode=source.modes.decontam_mode,
        )
    if stage == StageName.COMMIT_DB:
        return run_commit_db(
            db=db,
            source=source,
            main_commit_sha=main_commit_sha,
            run_id=run_id,
            stage_commit_sha=stage_commit_sha,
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
    stop_before_commit: bool = False,
) -> SourceRunOutcome:
    """Run the unified single-loop pipeline for one source from its earliest missing valid stage."""
    effective_run_id = run_id or uuid4()
    target_stages = PER_SOURCE_STAGES[:-1] if stop_before_commit else PER_SOURCE_STAGES
    executed: list[StageName] = []
    infra_block: PendingInfraBlock | None = None

    while True:
        valid = db.get_valid_receipts(source.source_id)
        if any(_is_non_passing(r) for r in valid.values()):
            break

        next_stage = _first_missing_stage(valid, target_stages)
        if next_stage is None:
            break

        result = _run_one_stage(
            db=db,
            deps=deps,
            source=source,
            stage=next_stage,
            verb=verb,
            run_id=effective_run_id,
            iris_job_id=iris_job_id,
            stage_commit_sha=stage_commit_sha,
            main_commit_sha=main_commit_sha,
            on_main=on_main,
        )
        executed.append(next_stage)

        if isinstance(result, PendingInfraBlock):
            infra_block = result
            break
        if _is_non_passing(result):
            break

    reg = db.get_registry_row(source.source_id)
    final_status = reg.status if reg is not None else SourceStatus.PENDING
    return SourceRunOutcome(
        source_id=source.source_id,
        final_status=final_status,
        executed_stages=executed,
        receipts=db.get_valid_receipts(source.source_id),
        infra_block=infra_block,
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
    on_main: bool = True,
    stop_before_commit: bool = False,
) -> BatchRunOutcome:
    """Execute Stage 0 spec_sync + unified per-source loop + end-of-run Infra Action List."""
    effective_run_id = run_id or uuid4()
    revocations = run_spec_sync(
        db=db,
        specs=specs,
        git_commit_sha=stage_commit_sha,
        on_main=on_main,
    )

    outcomes: list[SourceRunOutcome] = []
    for source in specs:
        outcomes.append(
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
                stop_before_commit=stop_before_commit,
            )
        )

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
    candidate_app_sha: str,
    main_commit_sha: str,
    stage_commit_sha: str,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
) -> ReleaseRunOutcome:
    """Execute the global release pipeline: snapshot_db -> compat_probe -> flip_live."""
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
        candidate_app_sha=candidate_app_sha,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
    )

    flip = run_flip_live(
        db=db,
        marina=deps.marina,
        playwright=deps.playwright,
        load_id=load_id,
        candidate_app_sha=candidate_app_sha,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
    )

    return ReleaseRunOutcome(
        run_id=effective_run_id,
        load_id=load_id,
        snapshot_receipt=snap,
        compat_probe_receipt=probe,
        flip_live_receipt=flip,
    )
