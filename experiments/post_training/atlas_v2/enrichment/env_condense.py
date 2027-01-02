# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: env_condense (Dockerfile condensation / derived-source fork)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from uuid import UUID, uuid4

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    DuplicateGroupMember,
    IntegrityError,
    PrerequisiteMissingError,
    RLSource,
    SourceInfraBlock,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.stages.build_env import EnvBuilder, run_build_env
from experiments.post_training.atlas_v2.stages.commit_db import (
    GitAncestorFn,
    git_is_ancestor,
    run_commit_db,
)
from experiments.post_training.atlas_v2.stages.dedup import (
    DedupOutput,
    compute_grading_environment_evidence,
    dedup_fingerprint_and_tag,
    dedup_output_ref,
    write_dedup_outputs,
)
from experiments.post_training.atlas_v2.stages.runtime_check import (
    FailureTriageJudge,
    RuntimeControlRunner,
    run_runtime_check,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

INHERITED_STAGES: tuple[StageName, ...] = (
    StageName.LICENSE_CHECK,
    StageName.ARCHIVE,
    StageName.QC_REVIEW,
)


@dataclass(frozen=True)
class EnvCondenseResult:
    parent_source_id: str
    child_source_id: str
    group_id: str
    retained_tasks: int
    dropped_from_parent: int
    final_status: SourceStatus
    commit_receipt: StageReceipt | None
    infra_block: SourceInfraBlock | None = None


def verify_condensed_subset_integrity(
    *,
    parent_tasks: Sequence[TaskSpec],
    child_tasks: Sequence[TaskSpec],
) -> None:
    """Assert every child task is an exact prompt/answer member of the parent (only Dockerfile may change)."""
    if not child_tasks:
        raise IntegrityError("env_condense child_tasks must be non-empty")

    parent_by_id = {t.task_id: t for t in parent_tasks}
    seen_child_ids: set[str] = set()
    for child in child_tasks:
        if child.task_id in seen_child_ids:
            raise IntegrityError(f"Duplicate task_id in condensed child: {child.task_id}")
        seen_child_ids.add(child.task_id)

        parent = parent_by_id.get(child.task_id)
        if parent is None:
            raise IntegrityError(f"Child task_id {child.task_id!r} does not exist in parent source")

        if replace(child, dockerfile=parent.dockerfile) != parent:
            raise IntegrityError(f"Condensed task {child.task_id!r} differs from its parent outside the Dockerfile.")


def _inherit_and_stage_child_receipts(
    *,
    db: AtlasDb,
    parent_source_id: str,
    parent_receipts: dict[StageName, StageReceipt],
    child_source: RLSource,
    condensed_tasks: Sequence[TaskSpec],
    dedup_out: DedupOutput,
    tasks_uri: str,
    tasks_sha256: str,
    fp_uri: str,
    fp_sha256: str,
    stage_commit_sha: str,
    main_commit_sha: str,
    run_id: UUID,
    iris_job_id: str | None,
    git_ancestor_fn: GitAncestorFn,
) -> None:
    """Atomically register the derived child source and record inherited + condensed dedup receipts."""
    with db.stage_lease(
        source_id=child_source.source_id,
        stage=StageName.DEDUP,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=300,
    ) as lock:
        with db.transaction() as tx:
            tx.upsert_registry_status(
                source_id=child_source.source_id,
                status=SourceStatus.PENDING,
                parent_source_id=parent_source_id,
                upstream=child_source.upstream,
                digests=child_source.component_digests(),
                spec_commit_sha=child_source.spec_commit_sha,
                on_main=git_ancestor_fn(child_source.spec_commit_sha, main_commit_sha),
            )
            for stage in INHERITED_STAGES:
                parent_r = parent_receipts[stage]
                tx.insert_stage_receipt(
                    source_id=child_source.source_id,
                    stage=stage,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "inherited_from_parent": parent_source_id,
                        "parent_receipt_id": str(parent_r.receipt_id),
                    },
                    output_ref=parent_r.output_ref,
                )

            tx.insert_stage_receipt(
                source_id=child_source.source_id,
                stage=StageName.CONVERT,
                stage_commit_sha=stage_commit_sha,
                input_pin={"derived_from_parent": parent_source_id},
                output_ref={
                    "disposition": "pass",
                    "converted_uri": tasks_uri,
                    "converted_sha256": tasks_sha256,
                    "raw_rows": len(condensed_tasks),
                    "converted_rows": len(condensed_tasks),
                },
            )
            tx.insert_stage_receipt(
                source_id=child_source.source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin={"derived_from_parent": parent_source_id},
                output_ref=dedup_output_ref(
                    dedup_out,
                    source_id=child_source.source_id,
                    tasks_uri=tasks_uri,
                    tasks_sha256=tasks_sha256,
                    fp_uri=fp_uri,
                    fp_sha256=fp_sha256,
                    input_tasks=len(condensed_tasks),
                ),
            )
            tx.release_source_lock(lock)


def run_env_condense(
    *,
    db: AtlasDb,
    store: ObjectStore,
    env_builder: EnvBuilder,
    runtime_runner: RuntimeControlRunner,
    triage_judge: FailureTriageJudge,
    parent_source_id: str,
    child_source: RLSource,
    condensed_tasks: Sequence[TaskSpec],
    main_commit_sha: str,
    stage_commit_sha: str,
    run_id: UUID | None = None,
    iris_job_id: str | None = None,
    git_ancestor_fn: GitAncestorFn = git_is_ancestor,
    storage_root: str,
) -> EnvCondenseResult:
    """Fork an Available parent with condensed Dockerfiles, inheriting 1/2/7/8 and running fresh 5/6/9."""
    effective_run_id = run_id or uuid4()

    parent_row = db.get_registry_row(parent_source_id)
    if parent_row is None or parent_row.status != SourceStatus.AVAILABLE:
        raise PrerequisiteMissingError(f"Parent source {parent_source_id!r} must be Available")

    parent_receipts = db.get_valid_receipts(parent_source_id)
    required_parent = (*INHERITED_STAGES, StageName.DEDUP, StageName.DECONTAMINATE, StageName.COMMIT_DB)
    missing = [s.value for s in required_parent if s not in parent_receipts]
    if missing:
        raise PrerequisiteMissingError(f"Parent {parent_source_id!r} missing valid receipts: {missing}")

    parent_commit_out = parent_receipts[StageName.COMMIT_DB].output_ref
    parent_raw = store.read_parquet_verified(
        str(parent_commit_out["final_tasks_uri"]),
        expected_sha256=str(parent_commit_out["final_tasks_sha256"]),
    )
    parent_tasks = [TaskSpec.from_row(r) for r in parent_raw]
    verify_condensed_subset_integrity(parent_tasks=parent_tasks, child_tasks=condensed_tasks)

    dedup_out = dedup_fingerprint_and_tag(list(condensed_tasks))
    out_prefix = str(
        StoragePath.parse(storage_root) / "deduped" / slug(child_source.source_id) / "condensed" / str(effective_run_id)
    )
    artifacts = write_dedup_outputs(store, out_prefix=out_prefix, dedup_out=dedup_out)
    _inherit_and_stage_child_receipts(
        db=db,
        parent_source_id=parent_source_id,
        parent_receipts=parent_receipts,
        child_source=child_source,
        condensed_tasks=condensed_tasks,
        dedup_out=dedup_out,
        tasks_uri=artifacts.tasks_uri,
        tasks_sha256=artifacts.tasks_sha256,
        fp_uri=artifacts.fingerprints_uri,
        fp_sha256=artifacts.fingerprints_sha256,
        stage_commit_sha=stage_commit_sha,
        main_commit_sha=main_commit_sha,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        git_ancestor_fn=git_ancestor_fn,
    )

    env_receipt = run_build_env(
        db=db,
        store=store,
        builder=env_builder,
        source_id=child_source.source_id,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        build_mode=child_source.modes.build_mode,
        storage_root=storage_root,
    )
    if isinstance(env_receipt, SourceInfraBlock):
        return EnvCondenseResult(
            parent_source_id=parent_source_id,
            child_source_id=child_source.source_id,
            group_id=f"dup:{slug(parent_source_id)}",
            retained_tasks=len(dedup_out.unique_tasks),
            dropped_from_parent=len(parent_tasks) - len(dedup_out.unique_tasks),
            final_status=SourceStatus.PENDING,
            commit_receipt=None,
            infra_block=env_receipt,
        )
    if env_receipt.output_ref.get("disposition") != "pass":
        return EnvCondenseResult(
            parent_source_id=parent_source_id,
            child_source_id=child_source.source_id,
            group_id=f"dup:{slug(parent_source_id)}",
            retained_tasks=0,
            dropped_from_parent=len(parent_tasks) - len(dedup_out.unique_tasks),
            final_status=SourceStatus.EXCLUDED,
            commit_receipt=None,
        )

    rt_result = run_runtime_check(
        db=db,
        store=store,
        runner=runtime_runner,
        triage_judge=triage_judge,
        source=child_source,
        run_id=effective_run_id,
        iris_job_id=iris_job_id,
        stage_commit_sha=stage_commit_sha,
        storage_root=storage_root,
    )
    if isinstance(rt_result, SourceInfraBlock):
        return EnvCondenseResult(
            parent_source_id=parent_source_id,
            child_source_id=child_source.source_id,
            group_id=f"dup:{slug(parent_source_id)}",
            retained_tasks=len(dedup_out.unique_tasks),
            dropped_from_parent=len(parent_tasks) - len(dedup_out.unique_tasks),
            final_status=SourceStatus.PENDING,
            commit_receipt=None,
            infra_block=rt_result,
        )
    if rt_result.output_ref.get("disposition") != "pass":
        return EnvCondenseResult(
            parent_source_id=parent_source_id,
            child_source_id=child_source.source_id,
            group_id=f"dup:{slug(parent_source_id)}",
            retained_tasks=0,
            dropped_from_parent=len(parent_tasks) - len(dedup_out.unique_tasks),
            final_status=SourceStatus.EXCLUDED,
            commit_receipt=None,
        )

    dropped_ids = set(env_receipt.output_ref["dropped_task_ids"]) | set(rt_result.output_ref["dropped_task_ids"])
    retained_tasks = [task for task in dedup_out.unique_tasks if task.task_id not in dropped_ids]
    final_uri, final_sha256 = artifacts.tasks_uri, artifacts.tasks_sha256
    if dropped_ids:
        final_uri, final_sha256 = store.write_parquet_immutable(
            str(StoragePath.parse(out_prefix) / "retained.parquet"), [task.to_row() for task in retained_tasks]
        )
    grading_environment = compute_grading_environment_evidence(retained_tasks, evidence_url=final_uri)
    parent_decontamination = parent_receipts[StageName.DECONTAMINATE]
    with db.stage_lease(
        source_id=child_source.source_id,
        stage=StageName.DECONTAMINATE,
        run_id=effective_run_id,
        iris_job_id=None,
    ):
        with db.transaction() as tx:
            tx.insert_stage_receipt(
                source_id=child_source.source_id,
                stage=StageName.DECONTAMINATE,
                stage_commit_sha=stage_commit_sha,
                input_pin={
                    "inherited_from_parent": parent_source_id,
                    "parent_receipt_id": str(parent_decontamination.receipt_id),
                    "decontamination": parent_decontamination.input_pin.get("decontamination"),
                    "decontam_mode": child_source.modes.decontam_mode.value,
                    "build_env_receipt_id": str(env_receipt.receipt_id),
                    "runtime_check_receipt_id": str(rt_result.receipt_id),
                },
                output_ref={
                    "disposition": "pass",
                    "contamination_status": "NO ISSUES",
                    "retained_tasks": len(retained_tasks),
                    "remediated_uri": final_uri,
                    "remediated_sha256": final_sha256,
                    "grading_environment": grading_environment.model_dump(mode="json"),
                },
            )

    commit_receipt = run_commit_db(
        db=db,
        source=child_source,
        main_commit_sha=main_commit_sha,
        run_id=effective_run_id,
        stage_commit_sha=stage_commit_sha,
        git_ancestor_fn=git_ancestor_fn,
    )

    group_id = f"dup:{slug(parent_source_id)}"
    overlap_fraction = len(retained_tasks) / len(parent_tasks)
    with db.transaction() as tx:
        tx.upsert_duplicate_group_members(
            [
                DuplicateGroupMember(
                    group_id=group_id,
                    source_id=parent_source_id,
                    parent_source_id=None,
                    overlap_fraction=1.0,
                    relation="canonical_parent",
                ),
                DuplicateGroupMember(
                    group_id=group_id,
                    source_id=child_source.source_id,
                    parent_source_id=parent_source_id,
                    overlap_fraction=overlap_fraction,
                    relation="env_condense_fork",
                ),
            ]
        )

    return EnvCondenseResult(
        parent_source_id=parent_source_id,
        child_source_id=child_source.source_id,
        group_id=group_id,
        retained_tasks=len(retained_tasks),
        dropped_from_parent=len(parent_tasks) - len(retained_tasks),
        final_status=SourceStatus.AVAILABLE,
        commit_receipt=commit_receipt,
    )
