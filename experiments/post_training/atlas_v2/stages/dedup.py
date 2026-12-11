# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 4: dedup (within-source dedup via taskcompendium.pipeline.fingerprints and static metadata)."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from finestore.rl.curation import GradingEnvironmentEvidence
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    Source,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.fingerprints import deduplication_key, semantic_digest
from taskcompendium.source_fingerprints import SourceFingerprint

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    DOWNSTREAM_CASCADE,
    TASKCOMPENDIUM_SPEC_KEY,
    BackendType,
    GraderType,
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
DEFAULT_DEDUP_VERSION = "v1"
_WHITESPACE_RE = re.compile(r"\s+")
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
    metadata: StaticAtlasMetadata


def normalize_prompt(prompt: str) -> str:
    return _WHITESPACE_RE.sub(" ", prompt.strip().lower())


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
    has_oracle = any(bool(t.reference_solution) for t in unique_tasks)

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
    """Resolve the canonical taskcompendium TaskSpec for deduplication_key / semantic_digest."""
    embedded = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    if isinstance(embedded, dict):
        return TaskCompendiumSpec.model_validate(embedded)
    return TaskCompendiumSpec(
        id=task.task_id,
        source=Source(dataset="atlas_v2", revision="0" * 40, row=task.task_id, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=normalize_prompt(task.prompt)),)),
        grader=NoGrader(reason="atlas_v2_dedup_projection"),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
    )


def dedup_fingerprint_and_tag(tasks: list[TaskSpec]) -> DedupOutput:
    """Deduplicate tasks via taskcompendium.pipeline.fingerprints, build fingerprints, and derive static metadata."""
    seen_keys: set[str] = set()
    unique_tasks: list[TaskSpec] = []
    fingerprints: list[TaskFingerprint] = []
    duplicate_count = 0

    for task in tasks:
        tc_spec = _to_taskcompendium_spec(task)
        dedup_key = deduplication_key(tc_spec)
        if dedup_key in seen_keys:
            duplicate_count += 1
            continue
        seen_keys.add(dedup_key)
        unique_tasks.append(task)
        norm = normalize_prompt(task.prompt)
        fingerprints.append(
            TaskFingerprint(
                task_id=task.task_id,
                prompt_sha256=semantic_digest(tc_spec, include_reference=False),
                minhash=compute_minhash_signature(norm),
            )
        )

    return DedupOutput(
        unique_tasks=unique_tasks,
        fingerprints=fingerprints,
        duplicate_count=duplicate_count,
        metadata=derive_static_metadata(unique_tasks),
    )


def build_source_fingerprint(dedup_out: DedupOutput, *, inputs: dict[str, str] | None = None) -> SourceFingerprint:
    """Build canonical taskcompendium.source_fingerprints.SourceFingerprint from Stage 4 output."""
    instruction_hashes = sorted({fp.prompt_sha256 for fp in dedup_out.fingerprints})
    task_id_hashes = sorted({sha256_bytes(fp.task_id.encode("utf-8")) for fp in dedup_out.fingerprints})
    combined_minhash: list[int] = []
    if dedup_out.fingerprints and dedup_out.fingerprints[0].minhash:
        width = len(dedup_out.fingerprints[0].minhash)
        combined_minhash = [
            min(fp.minhash[i] for fp in dedup_out.fingerprints if len(fp.minhash) > i) for i in range(width)
        ]
    return SourceFingerprint(
        seed=0,
        task_count=len(dedup_out.unique_tasks),
        within_source_duplicates=dedup_out.duplicate_count,
        sample_sha256=sha256_json(instruction_hashes),
        sample=[],
        instruction_minhash=combined_minhash,
        instruction_hashes=instruction_hashes,
        reference_hashes=[],
        test_hashes=[],
        task_id_hashes=task_id_hashes,
        url_hashes=[],
        lineage=[],
        inputs=dict(inputs or {}),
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
    unique_tasks: list[TaskSpec],
    *,
    evidence_url: str,
) -> GradingEnvironmentEvidence:
    """Compute canonical GradingEnvironmentEvidence census directly over the deduplicated TaskSpecs."""
    required_counts: Counter[str] = Counter()
    declared_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    for task in unique_tasks:
        env_kind = _task_grading_environment_kind(task)
        required_counts[env_kind] += 1
        declared_counts[env_kind] += 1
        status_counts["assessed"] += 1
    return GradingEnvironmentEvidence(
        assessed_tasks=len(unique_tasks),
        required_counts=dict(sorted(required_counts.items())),
        declared_counts=dict(sorted(declared_counts.items())),
        status_counts=dict(sorted(status_counts.items())),
        reason_counts={},
        evidence_url=evidence_url,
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


def write_dedup_outputs(
    store: ObjectStore,
    *,
    out_prefix: str,
    dedup_out: DedupOutput,
) -> tuple[str, str, str, str]:
    """Write the canonical dedup tasks.parquet + fingerprints.parquet pair under a prefix."""
    tasks_uri, tasks_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "tasks.parquet"),
        [t.to_row() for t in dedup_out.unique_tasks],
    )
    fp_uri, fp_sha256 = store.write_parquet_immutable(
        prefix_join(out_prefix, "fingerprints.parquet"),
        [fp.to_row() for fp in dedup_out.fingerprints],
    )
    return tasks_uri, tasks_sha256, fp_uri, fp_sha256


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
    """Build the canonical Stage 4 dedup receipt output_ref shared by run_dedup and its enrichments."""
    _validate_dedup_metadata(source_id, dedup_out)
    return {
        "disposition": "pass",
        "tasks_uri": tasks_uri,
        "tasks_sha256": tasks_sha256,
        "fingerprints_uri": fp_uri,
        "fingerprints_sha256": fp_sha256,
        "source_fingerprint_sha256": (
            build_source_fingerprint(dedup_out, inputs={"tasks_sha256": tasks_sha256}).sample_sha256
        ),
        "input_tasks": input_tasks,
        "unique_tasks": len(dedup_out.unique_tasks),
        "within_source_duplicates": dedup_out.duplicate_count,
        "shape_tags": dedup_out.metadata.shape_tags,
        "requires_image": dedup_out.metadata.requires_image,
        "grader_type": dedup_out.metadata.grader_type,
        "shared_vs_separate_grader": dedup_out.metadata.shared_vs_separate_grader,
        "grading_environment": (
            compute_grading_environment_evidence(
                dedup_out.unique_tasks,
                evidence_url=tasks_uri,
            ).model_dump(mode="json")
        ),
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
    storage_root: str = DEFAULT_STORAGE_ROOT,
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
        out = dedup_fingerprint_and_tag(tasks)

        out_prefix = str(
            StoragePath.parse(storage_root)
            / "deduped"
            / slug(source_id)
            / str(conv.output_ref["converted_sha256"])[:12]
            / dedup_version.strip("/")
        )
        tasks_uri, tasks_sha256, fp_uri, fp_sha256 = write_dedup_outputs(store, out_prefix=out_prefix, dedup_out=out)

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DEDUP,
                stage_commit_sha=stage_commit_sha,
                input_pin={"convert_receipt_id": str(conv.receipt_id), "dedup_version": dedup_version},
                output_ref=dedup_output_ref(
                    out,
                    source_id=source_id,
                    tasks_uri=tasks_uri,
                    tasks_sha256=tasks_sha256,
                    fp_uri=fp_uri,
                    fp_sha256=fp_sha256,
                    input_tasks=len(tasks),
                ),
            )
            tx.revoke_downstream_if_output_changed(
                source_id=source_id,
                by_stage=StageName.DEDUP,
                stages=DOWNSTREAM_CASCADE[StageName.DEDUP],
                output_key="tasks_sha256",
                new_value=tasks_sha256,
            )
            tx.release_source_lock(lock)
        return receipt
