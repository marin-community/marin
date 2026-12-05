# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 4: dedup (format-agnostic within-source dedup, fingerprints, and static Atlas metadata)."""

import hashlib
import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    BackendType,
    GraderType,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskSpec,
    sha256_bytes,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

DEDUPED_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/deduped"
DEFAULT_DEDUP_VERSION = "v1"
_WHITESPACE_RE = re.compile(r"\s+")
_MINHASH_NUM_BANDS = 16


@dataclass(frozen=True)
class DedupStats:
    unique_count: int
    duplicate_count: int
    shape_tags: list[str]
    requires_image: bool
    grader_type: str
    shared_vs_separate_grader: str
    has_oracle: bool
    backend_capabilities: list[str]
    assigned_backend: str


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


def dedup_fingerprint_and_tag(
    tasks: list[TaskSpec],
) -> tuple[list[TaskSpec], list[dict[str, Any]], DedupStats]:
    """Deduplicate tasks by normalized prompt SHA-256, build fingerprints, and compute static metadata."""
    seen_hashes: set[str] = set()
    unique_tasks: list[TaskSpec] = []
    fingerprints: list[dict[str, Any]] = []
    duplicate_count = 0

    for task in tasks:
        norm = normalize_prompt(task.prompt)
        prompt_sha = sha256_bytes(norm.encode("utf-8"))
        if prompt_sha in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(prompt_sha)
        unique_tasks.append(task)
        fingerprints.append(
            {
                "task_id": task.task_id,
                "prompt_sha256": prompt_sha,
                "minhash": compute_minhash_signature(norm),
            }
        )

    requires_image = any(t.dockerfile is not None for t in unique_tasks)
    has_oracle = any(bool(t.reference_solution) for t in unique_tasks)

    grader_types = sorted({t.grader_type.value for t in unique_tasks})
    grader_type = grader_types[0] if len(grader_types) == 1 else "mixed"

    unique_grader_configs = {
        sha256_bytes((t.grader_type.value + str(sorted(t.grader_config.items()))).encode("utf-8")) for t in unique_tasks
    }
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

    shape_tags: list[str] = []
    shape_tags.append("containerized" if requires_image else "image_free")
    if has_oracle:
        shape_tags.append("has_oracle")
    shape_tags.append(f"grader:{grader_type}")

    stats = DedupStats(
        unique_count=len(unique_tasks),
        duplicate_count=duplicate_count,
        shape_tags=sorted(shape_tags),
        requires_image=requires_image,
        grader_type=grader_type,
        shared_vs_separate_grader=shared_vs_separate,
        has_oracle=has_oracle,
        backend_capabilities=backend_capabilities,
        assigned_backend=assigned_backend,
    )
    return unique_tasks, fingerprints, stats


def run_dedup(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    dedup_version: str = DEFAULT_DEDUP_VERSION,
) -> StageReceipt:
    """Execute Stage 4 (dedup) atomically for a single source."""
    lock = db.acquire_source_lock(
        source_id=source_id,
        stage=StageName.DEDUP,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=600,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=600):
            if existing := db.get_valid_receipt(source_id, StageName.DEDUP):
                db.release_source_lock(lock)
                return existing

            conv = db.get_valid_receipt(source_id, StageName.CONVERT)
            if conv is None or conv.output_ref.get("disposition") != "pass":
                raise PrerequisiteMissingError("valid convert receipt required")

            raw_rows = store.read_parquet_verified(
                conv.output_ref["converted_uri"],
                expected_sha256=conv.output_ref["converted_sha256"],
            )
            tasks = [TaskSpec.from_row(r) for r in raw_rows]
            deduped_tasks, fingerprints, stats = dedup_fingerprint_and_tag(tasks)

            out_prefix = (
                f"{DEDUPED_BUCKET_PREFIX}/{slug(source_id)}/"
                f"{conv.output_ref['converted_sha256'][:12]}/{dedup_version}"
            )
            tasks_uri, tasks_sha256 = store.write_parquet_immutable(
                f"{out_prefix}/tasks.parquet",
                [t.to_row() for t in deduped_tasks],
            )
            fp_uri, fp_sha256 = store.write_parquet_immutable(
                f"{out_prefix}/fingerprints.parquet",
                fingerprints,
            )

            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source_id,
                    stage=StageName.DEDUP,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "convert_receipt_id": str(conv.receipt_id),
                        "dedup_version": dedup_version,
                    },
                    output_ref={
                        "disposition": "pass",
                        "tasks_uri": tasks_uri,
                        "tasks_sha256": tasks_sha256,
                        "fingerprints_uri": fp_uri,
                        "fingerprints_sha256": fp_sha256,
                        "input_tasks": len(tasks),
                        "unique_tasks": stats.unique_count,
                        "within_source_duplicates": stats.duplicate_count,
                        "shape_tags": stats.shape_tags,
                        "requires_image": stats.requires_image,
                        "grader_type": stats.grader_type,
                        "shared_vs_separate_grader": stats.shared_vs_separate_grader,
                        "has_oracle": stats.has_oracle,
                        "backend_capabilities": stats.backend_capabilities,
                        "assigned_backend": stats.assigned_backend,
                    },
                )
                tx.revoke_downstream_if_output_changed(
                    source_id=source_id,
                    by_stage=StageName.DEDUP,
                    stages=(
                        StageName.BUILD_ENV,
                        StageName.RUNTIME_CHECK,
                        StageName.QC_REVIEW,
                        StageName.DECONTAMINATE,
                        StageName.COMMIT_DB,
                    ),
                    output_key="tasks_sha256",
                    new_value=tasks_sha256,
                )
                tx.release_source_lock(lock)
            return receipt
    except Exception:
        db.release_source_lock(lock)
        raise
