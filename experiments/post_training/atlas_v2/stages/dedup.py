# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 4: dedup (within-source dedup via taskcompendium.pipeline.fingerprints and static metadata)."""

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from finestore.rl.curation import GradingEnvironmentEvidence
from finestore.rl.status_taxonomy import ExclusionReason
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    Source,
    TextMessage,
    grader_collects_task_machine,
    grader_environment,
    grades_in_agent_machine,
    grades_in_process,
    grades_with_judge,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.fingerprints import exact_task_digest, normalized_prompt_text
from taskcompendium.task_key import parse_task_key

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DOWNSTREAM_CASCADE,
    TASKCOMPENDIUM_SPEC_KEY,
    BackendType,
    GraderType,
    IntegrityError,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskFingerprint,
    TaskSpec,
    sha256_bytes,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

DEDUP_LEASE_TTL = 600
DEFAULT_DEDUP_VERSION = "v3"
"""``v3`` identifies the exact-duplicate identity: the whole canonical task rather than
taskcompendium's prompt-and-environment grouping key. It is part of the immutable output prefix, so
the bump rebuilds every source instead of colliding with the ``v2`` artifacts."""
DEDUP_BASIS_EMBEDDED_SPEC = "taskcompendium_spec"
DEDUP_BASIS_ATLAS_ROW = "atlas_row"
_MINHASH_NUM_BANDS = 16
VALID_SHARED_VS_SEPARATE_GRADER: frozenset[str] = frozenset({"separate", "shared", "none"})
VALID_DEDUP_GRADER_TYPES: frozenset[str] = frozenset({*(g.value for g in GraderType), "mixed"})


@dataclass(frozen=True)
class StaticAtlasMetadata:
    shape_tags: list[str]
    requires_image: bool
    grader_type: str
    shared_vs_separate_grader: str
    has_oracle: bool
    backend_capabilities: list[str]
    assigned_backend: str


@dataclass(frozen=True)
class DedupOutput:
    unique_tasks: list[TaskSpec]
    fingerprints: list[TaskFingerprint]
    duplicate_count: int
    duplicate_groups: int
    identity_basis_counts: dict[str, int]
    metadata: StaticAtlasMetadata


def compute_minhash_signature(normalized_prompt: str, num_hashes: int = _MINHASH_NUM_BANDS) -> list[int]:
    """Deterministic lightweight MinHash signature over word 3-grams (or tokens if short)."""
    tokens = normalized_prompt.split()
    if len(tokens) >= 3:
        shingles = [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    else:
        shingles = tokens or [""]
    signature: list[int] = []
    for seed in range(num_hashes):
        seed_prefix = f"{seed}:".encode()
        min_val = min(
            int.from_bytes(hashlib.blake2b(seed_prefix + s.encode("utf-8"), digest_size=8).digest(), "big")
            & 0x7FFFFFFFFFFFFFFF
            for s in shingles
        )
        signature.append(min_val)
    return signature


def derive_static_metadata(unique_tasks: list[TaskSpec]) -> StaticAtlasMetadata:
    """Compute static Atlas metadata (grader type, oracle presence, assigned backend) without containers."""
    requires_image = any(t.dockerfile is not None for t in unique_tasks)
    has_oracle = any(task.has_golden_control or bool(task.reference_solution) for task in unique_tasks)

    grader_types = sorted({t.grader_type.value for t in unique_tasks})
    grader_type = grader_types[0] if len(grader_types) == 1 else "mixed"

    unique_grader_configs = {
        sha256_bytes((t.grader_type.value + str(sorted(t.grader_config.items()))).encode("utf-8")) for t in unique_tasks
    }
    if grader_type == GraderType.NO_GRADER.value:
        shared_vs_separate = "none"
    else:
        shared_vs_separate = "shared" if len(unique_grader_configs) <= 1 else "separate"

    if requires_image:
        backend_capabilities = [BackendType.DAYTONA.value]
        assigned_backend = BackendType.DAYTONA.value
    elif any(t.grader_type == GraderType.UNIT_TEST for t in unique_tasks):
        backend_capabilities = [BackendType.SHELLBOX.value, BackendType.DAYTONA.value]
        assigned_backend = BackendType.SHELLBOX.value
    else:
        backend_capabilities = [BackendType.LOCAL.value, BackendType.SHELLBOX.value]
        assigned_backend = BackendType.LOCAL.value

    shape_tags = ["containerized" if requires_image else "image_free", f"grader:{grader_type}"]
    if has_oracle:
        shape_tags.append("has_oracle")

    return StaticAtlasMetadata(
        shape_tags=sorted(shape_tags),
        requires_image=requires_image,
        grader_type=grader_type,
        shared_vs_separate_grader=shared_vs_separate,
        has_oracle=has_oracle,
        backend_capabilities=backend_capabilities,
        assigned_backend=assigned_backend,
    )


def _to_taskcompendium_spec(task: TaskSpec) -> TaskCompendiumSpec:
    """Resolve the canonical taskcompendium TaskSpec for semantic deduplication."""
    embedded = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    if isinstance(embedded, dict):
        return TaskCompendiumSpec.model_validate(embedded)
    return TaskCompendiumSpec(
        id=task.task_id,
        source=Source(dataset="atlas_v2", revision="0" * 40, row=task.task_id, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=normalized_prompt_text(task.prompt)),)),
        grader=NoGrader(reason="atlas_v2_dedup_projection"),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
    )


def _exact_task_key(task: TaskSpec) -> tuple[str, str]:
    """Return the exact-duplicate identity of one task and the basis it was computed from.

    The identity is the whole canonical task, not a prompt or a grouping key: two rows collapse
    only when prompt, grader, environment, resources, and every other semantic field agree. Only
    import identity is left out (``task_id`` and the ``taskcompendium_spec`` ``id``/``source``), and
    the prompt text is normalized first so formatting-only variants still collapse. Two tasks that
    share a template prompt but differ in grader, files, or per-instance data both survive.
    """
    embedded = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    if isinstance(embedded, dict):
        return exact_task_digest(TaskCompendiumSpec.model_validate(embedded)), DEDUP_BASIS_EMBEDDED_SPEC
    row = {key: value for key, value in task.to_row().items() if key not in ("task_id", "task_json")}
    row["prompt"] = normalized_prompt_text(task.prompt)
    return sha256_json(row), DEDUP_BASIS_ATLAS_ROW


def qc_drop_task_digest(task: TaskSpec) -> str:
    """Bind an explicit QC drop to the task content, independent of import provenance."""
    row = task.to_row()
    del row["task_json"]
    del row["has_golden_control"]
    # Measures stamped after the recorded drops were taken are not task content.
    del row["declared_turn_timeout"]
    if TASKCOMPENDIUM_SPEC_KEY in task.grader_config:
        grader_config = dict(task.grader_config)
        grader_config[TASKCOMPENDIUM_SPEC_KEY] = _to_taskcompendium_spec(task).model_dump(
            mode="json", exclude={"source"}
        )
        row["grader_config_json"] = grader_config
    return sha256_json(row)


def _recorded_qc_drops(receipts: list[StageReceipt], store: ObjectStore) -> set[tuple[str, str]]:
    drops: set[tuple[str, str]] = set()
    by_id = {str(receipt.receipt_id): receipt for receipt in receipts}
    for receipt in receipts:
        if not receipt.input_pin.get("qc_drop"):
            continue
        digests = receipt.input_pin.get("dropped_task_digests")
        if digests is not None:
            drops.update(digests.items())
            continue

        parent = by_id.get(receipt.input_pin["parent_dedup_receipt_id"])
        if parent is None:
            raise IntegrityError(f"QC drop receipt {receipt.receipt_id} has no retained parent receipt")
        dropped_ids = {parse_task_key(key).task_id for key in receipt.input_pin["dropped_task_keys"]}
        rows = store.read_parquet_verified(parent.output_ref["tasks_uri"], parent.output_ref["tasks_sha256"])
        recovered = {
            str(row["task_id"]): qc_drop_task_digest(TaskSpec.from_row(row))
            for row in rows
            if row["task_id"] in dropped_ids
        }
        if recovered.keys() != dropped_ids:
            raise IntegrityError(f"QC drop receipt {receipt.receipt_id} cannot be reconciled with its parent tasks")
        drops.update(recovered.items())
    return drops


def dedup_fingerprint_and_tag(tasks: list[TaskSpec]) -> DedupOutput:
    """Collapse exact-duplicate tasks, build prompt fingerprints, and derive static metadata.

    Two tasks collapse only when their whole canonical task agrees; a repeated template prompt
    with per-instance data, a different grader, or different files keeps both rows.
    """
    seen_keys: set[str] = set()
    unique_tasks: list[TaskSpec] = []
    fingerprints: list[TaskFingerprint] = []
    duplicate_count = 0
    duplicate_groups: set[str] = set()
    basis_counts: Counter[str] = Counter()

    for task in tasks:
        dedup_key, basis = _exact_task_key(task)
        basis_counts[basis] += 1
        if dedup_key in seen_keys:
            duplicate_count += 1
            duplicate_groups.add(dedup_key)
            continue
        seen_keys.add(dedup_key)
        unique_tasks.append(task)
        norm = normalized_prompt_text(task.prompt)
        fingerprints.append(
            TaskFingerprint(
                task_id=task.task_id,
                normalized_prompt_sha256=sha256_bytes(norm.encode("utf-8")),
                minhash=compute_minhash_signature(norm),
            )
        )

    return DedupOutput(
        unique_tasks=unique_tasks,
        fingerprints=fingerprints,
        duplicate_count=duplicate_count,
        duplicate_groups=len(duplicate_groups),
        identity_basis_counts=dict(sorted(basis_counts.items())),
        metadata=derive_static_metadata(unique_tasks),
    )


def _task_grading_environment_kind(task: TaskSpec) -> str:
    if task.dockerfile is not None:
        return "docker_image"
    if task.grader_type == GraderType.UNIT_TEST:
        return "shellbox"
    if task.grader_type == GraderType.NO_GRADER:
        return "none"
    return "in_process"


def compute_grading_environment_evidence(
    tasks: Iterable[TaskSpec],
    *,
    evidence_url: str,
) -> GradingEnvironmentEvidence:
    """Compare required and declared grading placements for the retained population."""
    required_counts: Counter[str] = Counter()
    declared_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    missing_artifact_counts: Counter[str] = Counter()
    package_lock_exists: dict[str, bool] = {}
    for task in tasks:
        if TASKCOMPENDIUM_SPEC_KEY not in task.grader_config:
            required_counts[_task_grading_environment_kind(task)] += 1
            declared_counts["unavailable"] += 1
            status_counts["unavailable"] += 1
            reason_counts["missing_taskcompendium_grader"] += 1
            continue

        spec = _to_taskcompendium_spec(task)
        grader = spec.grader
        if isinstance(grader, NoGrader) or grades_in_process(grader):
            kind = "none" if isinstance(grader, NoGrader) else "in_process"
            required_counts[kind] += 1
            declared_counts[kind] += 1
            status_counts["matched"] += 1
            reason_counts[kind] += 1
            continue

        shared = grades_in_agent_machine(grader)
        environment = spec.environment_requirements if shared else grader_environment(grader)
        if environment is None and grades_with_judge(grader):
            required_counts["judge"] += 1
            declared_counts["judge"] += 1
            status_counts["matched"] += 1
            reason_counts["judge_service"] += 1
            continue

        requires_shared = spec.answer_type == AnswerType.WORKSPACE_STATE and not grader_collects_task_machine(grader)
        required_counts["shared" if requires_shared else "separate"] += 1
        if environment is None or environment == EnvironmentRequirements():
            declared_counts["unavailable"] += 1
            status_counts["unavailable"] += 1
            reason_counts["missing_grader_environment"] += 1
            continue

        declared_counts["shared" if shared else "separate"] += 1
        if (lock := environment.packages_lock) is not None:
            if lock not in package_lock_exists:
                package_lock_exists[lock] = StoragePath.parse(lock).exists()
            if not package_lock_exists[lock]:
                missing_artifact_counts[lock] += 1
                status_counts["unavailable"] += 1
                reason_counts["missing_grader_package_lock"] += 1
                continue
        if requires_shared and not shared:
            status_counts["mismatch"] += 1
            reason_counts["workspace_state_requires_shared_grader"] += 1
        else:
            status_counts["matched"] += 1
            reason_counts["declared_grader_placement"] += 1
    return GradingEnvironmentEvidence(
        assessed_tasks=sum(required_counts.values()),
        required_counts=dict(sorted(required_counts.items())),
        declared_counts=dict(sorted(declared_counts.items())),
        status_counts=dict(sorted(status_counts.items())),
        reason_counts=dict(sorted(reason_counts.items())),
        evidence_url=evidence_url,
        missing_artifact_counts=dict(sorted(missing_artifact_counts.items())),
    )


def _validate_dedup_metadata(source_id: str | None, dedup_out: DedupOutput) -> None:
    """Fail fast on non-canonical grader metadata before any dedup receipt is written."""
    meta = dedup_out.metadata
    origin = source_id or "dedup output"
    if not meta.grader_type or meta.grader_type not in VALID_DEDUP_GRADER_TYPES:
        raise ValueError(f"Stage 4 dedup requires canonical grader_type for {origin!r}, got {meta.grader_type!r}")
    if meta.shared_vs_separate_grader not in VALID_SHARED_VS_SEPARATE_GRADER:
        raise ValueError(
            f"Stage 4 dedup requires shared_vs_separate_grader in "
            f"{sorted(VALID_SHARED_VS_SEPARATE_GRADER)} for {origin!r}, got {meta.shared_vs_separate_grader!r}"
        )


@dataclass(frozen=True)
class DedupArtifacts:
    """The immutable dedup task and fingerprint artifacts written for one source."""

    tasks_uri: str
    tasks_sha256: str
    fingerprints_uri: str
    fingerprints_sha256: str


def write_dedup_outputs(
    store: ObjectStore,
    *,
    out_prefix: str,
    dedup_out: DedupOutput,
) -> DedupArtifacts:
    """Write the canonical dedup tasks.parquet + fingerprints.parquet pair under a prefix."""
    tasks_uri, tasks_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "tasks.parquet"),
        [t.to_row() for t in dedup_out.unique_tasks],
    )
    fp_uri, fp_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "fingerprints.parquet"),
        [fp.to_row() for fp in dedup_out.fingerprints],
    )
    return DedupArtifacts(
        tasks_uri=tasks_uri,
        tasks_sha256=tasks_sha256,
        fingerprints_uri=fp_uri,
        fingerprints_sha256=fp_sha256,
    )


def dedup_output_ref(
    dedup_out: DedupOutput,
    *,
    source_id: str | None,
    tasks_uri: str,
    tasks_sha256: str,
    fp_uri: str,
    fp_sha256: str,
    input_tasks: int,
) -> dict[str, Any]:
    """Build the Stage 4 dedup receipt output_ref, rejecting non-canonical grader metadata."""
    _validate_dedup_metadata(source_id, dedup_out)
    return {
        "disposition": "pass",
        "tasks_uri": tasks_uri,
        "tasks_sha256": tasks_sha256,
        "fingerprints_uri": fp_uri,
        "fingerprints_sha256": fp_sha256,
        "input_tasks": input_tasks,
        "unique_tasks": len(dedup_out.unique_tasks),
        "within_source_duplicates": dedup_out.duplicate_count,
        "exact_duplicate_tasks": dedup_out.duplicate_count,
        "exact_duplicate_groups": dedup_out.duplicate_groups,
        "dedup_identity": "full_task_spec",
        "dedup_identity_basis_counts": dedup_out.identity_basis_counts,
        "shape_tags": dedup_out.metadata.shape_tags,
        "requires_image": dedup_out.metadata.requires_image,
        "grader_type": dedup_out.metadata.grader_type,
        "shared_vs_separate_grader": dedup_out.metadata.shared_vs_separate_grader,
        "has_oracle": dedup_out.metadata.has_oracle,
        "backend_capabilities": dedup_out.metadata.backend_capabilities,
        "assigned_backend": dedup_out.metadata.assigned_backend,
    }


def run_dedup(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    dedup_version: str = DEFAULT_DEDUP_VERSION,
    storage_root: str,
) -> StageReceipt:
    """Execute Stage 4 (dedup) atomically for a single source."""
    with db.stage_lease(
        source_id=source_id,
        stage=StageName.DEDUP,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=DEDUP_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source_id, StageName.DEDUP):
            return existing

        conv = db.get_valid_receipt(source_id, StageName.CONVERT)
        if conv is None or conv.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid convert receipt required")

        raw_rows = store.read_parquet_verified(
            conv.output_ref["converted_uri"],
            expected_sha256=conv.output_ref["converted_sha256"],
        )
        tasks = [TaskSpec.from_row(r) for r in raw_rows]
        recorded_drops = _recorded_qc_drops(db.list_stage_receipts(source_id, StageName.DEDUP), store)
        drop_candidates = {task_id for task_id, _ in recorded_drops}
        retained: list[TaskSpec] = []
        reapplied: set[tuple[str, str]] = set()
        for task in tasks:
            if task.task_id in drop_candidates:
                identity = (task.task_id, qc_drop_task_digest(task))
                if identity in recorded_drops:
                    reapplied.add(identity)
                    continue
            retained.append(task)
        reapplied_ids = sorted({task_id for task_id, _ in reapplied})
        input_pin = {
            "convert_receipt_id": str(conv.receipt_id),
            "dedup_version": dedup_version,
            "reapplied_qc_drop_ids": reapplied_ids,
        }
        if tasks and not retained:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={"input_tasks": len(tasks), "retained_tasks": 0},
                exclusion_reason=ExclusionReason.RETAINED_POPULATION_EMPTY,
            )
        out = dedup_fingerprint_and_tag(retained)

        out_prefix = (
            StoragePath.parse(storage_root)
            / "deduped"
            / slug(source_id)
            / str(conv.output_ref["converted_sha256"])[:12]
            / dedup_version.strip("/")
        )
        if reapplied_ids:
            out_prefix = out_prefix / sha256_json(sorted(reapplied))
        artifacts = write_dedup_outputs(store, out_prefix=str(out_prefix), dedup_out=out)

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref=dedup_output_ref(
                    out,
                    source_id=source_id,
                    tasks_uri=artifacts.tasks_uri,
                    tasks_sha256=artifacts.tasks_sha256,
                    fp_uri=artifacts.fingerprints_uri,
                    fp_sha256=artifacts.fingerprints_sha256,
                    input_tasks=len(tasks),
                ),
            )
            tx.revoke_downstream_if_output_changed(
                source_id=source_id,
                by_stage=StageName.DEDUP,
                stages=DOWNSTREAM_CASCADE[StageName.DEDUP],
                output_key="tasks_sha256",
                new_value=artifacts.tasks_sha256,
            )
            tx.release_source_lock(lock)
        return receipt
