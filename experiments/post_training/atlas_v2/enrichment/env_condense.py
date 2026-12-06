# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Async enrichment: env_condense (Dockerfile condensation / derived-source fork)."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID, uuid4

from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    DuplicateGroupMember,
    IntegrityError,
    PrerequisiteMissingError,
    RLSource,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    UnresolvableSourceInfraBlock,
    sha256_bytes,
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
    normalize_prompt,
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
    StageName.DECONTAMINATE,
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
    infra_block: UnresolvableSourceInfraBlock | None = None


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

        parent_sha = sha256_bytes(normalize_prompt(parent.prompt).encode("utf-8"))
        child_sha = sha256_bytes(normalize_prompt(child.prompt).encode("utf-8"))
        if parent_sha != child_sha:
            raise IntegrityError(f"Child task {child.task_id!r} modified prompt text (forbidden in env_condense)")
        if child.reference_solution != parent.reference_solution:
            raise IntegrityError(f"Child task {child.task_id!r} modified reference_solution (forbidden in env_condense)")
        if child.grader_type != parent.grader_type or child.grader_config != parent.grader_config:
            raise IntegrityError(f"Child task {child.task_id!r} modified grader contract (forbidden in env_condense)")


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
    meta = dedup_out.metadata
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
                out_ref = dict(parent_r.output_ref)
                if stage == StageName.DECONTAMINATE:
                    out_ref["input_tasks"] = len(dedup_out.unique_tasks)
                    out_ref["retained_tasks"] = len(dedup_out.unique_tasks)
                    out_ref["remediated_uri"] = tasks_uri
                    out_ref["remediated_sha256"] = tasks_sha256
                tx.insert_stage_receipt(
                    source_id=child_source.source_id,
                    stage=stage,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "inherited_from_parent": parent_source_id,
                        "parent_receipt_id": str(parent_r.receipt_id),
                    },
                    output_ref=out_ref,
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
                output_ref={
                    "disposition": "pass",
                    "tasks_uri": tasks_uri,
                    "tasks_sha256": tasks_sha256,
                    "fingerprints_uri": fp_uri,
                    "fingerprints_sha256": fp_sha256,
                    "input_tasks": len(condensed_tasks),
                    "unique_tasks": len(dedup_out.unique_tasks),
                    "within_source_duplicates": dedup_out.duplicate_count,
                    "shape_tags": meta.shape_tags,
                    "requires_image": meta.requires_image,
                    "grader_type": meta.grader_type,
                    "shared_vs_separate_grader": meta.shared_vs_separate_grader,
                    "grading_environment": (
                        compute_grading_environment_evidence(
                            dedup_out.unique_tasks,
                            evidence_url=tasks_uri,
                        ).model_dump(mode="json")
                    ),
                    "has_oracle": meta.has_oracle,
                    "backend_capabilities": meta.backend_capabilities,
                    "assigned_backend": meta.assigned_backend,
                },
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
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> EnvCondenseResult:
    """Fork an Available parent with condensed Dockerfiles, inheriting 1/2/7/8 and running fresh 5/6/9."""
    effective_run_id = run_id or uuid4()

    parent_row = db.get_registry_row(parent_source_id)
    if parent_row is None or parent_row.status != SourceStatus.AVAILABLE:
        raise PrerequisiteMissingError(f"Parent source {parent_source_id!r} must be Available")

    parent_receipts = db.get_valid_receipts(parent_source_id)
    required_parent = (*INHERITED_STAGES, StageName.DEDUP, StageName.COMMIT_DB)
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
    tasks_uri, tasks_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "tasks.parquet"),
        [t.to_row() for t in dedup_out.unique_tasks],
    )
    fp_uri, fp_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "fingerprints.parquet"),
        [fp.to_row() for fp in dedup_out.fingerprints],
    )
    _inherit_and_stage_child_receipts(
        db=db,
        parent_source_id=parent_source_id,
        parent_receipts=parent_receipts,
        child_source=child_source,
        condensed_tasks=condensed_tasks,
        dedup_out=dedup_out,
        tasks_uri=tasks_uri,
        tasks_sha256=tasks_sha256,
        fp_uri=fp_uri,
        fp_sha256=fp_sha256,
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
        runtime_mode=child_source.modes.runtime_mode,
        storage_root=storage_root,
    )
    if isinstance(rt_result, UnresolvableSourceInfraBlock):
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

    commit_receipt = run_commit_db(
        db=db,
        source=child_source,
        main_commit_sha=main_commit_sha,
        run_id=effective_run_id,
        stage_commit_sha=stage_commit_sha,
        git_ancestor_fn=git_ancestor_fn,
    )

    group_id = f"dup:{slug(parent_source_id)}"
    overlap_fraction = len(dedup_out.unique_tasks) / len(parent_tasks) if parent_tasks else 1.0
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
        retained_tasks=len(dedup_out.unique_tasks),
        dropped_from_parent=len(parent_tasks) - len(dedup_out.unique_tasks),
        final_status=SourceStatus.AVAILABLE,
        commit_receipt=commit_receipt,
    )
