# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 5: build_env (Dockerfile validation via task_curation.environment + Daytona timing)."""

import math
from dataclasses import asdict, dataclass
from typing import Protocol
from uuid import UUID

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STARTUP_TIMEOUT,
    DEFAULT_STORAGE_ROOT,
    DOWNSTREAM_CASCADE,
    ExecutionMode,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore
from experiments.post_training.task_curation.environment import (
    dockerfile_instructions,
    dockerfile_lines,
)
from experiments.post_training.task_curation.environment_fidelity import FROM as DOCKERFILE_FROM_RE

BUILD_ENV_LEASE_TTL = 3600
STARTUP_TIMEOUT_SAFETY_FACTOR = 1.5


@dataclass(frozen=True)
class UniqueEnvSpec:
    env_digest: str
    dockerfile: str
    declared_startup_timeout: float


@dataclass(frozen=True)
class EnvBuildResult:
    env_digest: str
    status: str  # "ready" | "static_failed" | "build_failed" | "timeout_undersized"
    build_seconds: float
    startup_seconds: float
    declared_startup_timeout: float
    snapshot_name: str | None = None
    ghcr_uri: str | None = None
    error: str | None = None

    def to_row(self) -> dict[str, object]:
        return asdict(self)


class EnvBuilder(Protocol):
    """Builds a unique Dockerfile on Daytona (and optionally pushes to GHCR)."""

    def build_and_time(self, env: UniqueEnvSpec, *, push_ghcr: bool = False) -> EnvBuildResult: ...


def static_check_dockerfile(env: UniqueEnvSpec) -> str | None:
    """Reject empty Dockerfiles, missing/unpinned/:latest FROM images, --privileged, or non-positive startup timeout."""
    try:
        lines = dockerfile_lines(env.dockerfile)
        instructions = dockerfile_instructions(env.dockerfile)
    except ValueError as exc:
        return str(exc)

    if not lines:
        return "empty Dockerfile"

    from_images: list[str] = []
    for line, keyword in zip(lines, instructions, strict=True):
        if "--privileged" in line:
            return "forbidden --privileged flag in Dockerfile"
        if keyword != "FROM":
            continue
        tokens = line.split()[1:]
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if tokens:
            from_images.append(tokens[0])
        elif match := DOCKERFILE_FROM_RE.match(line):
            from_images.append(match.group(1))

    if not from_images:
        return "Dockerfile missing FROM instruction"

    for image in from_images:
        if image.lower() == "scratch" or "@sha256:" in image:
            continue
        if ":" not in image:
            return f"unpinned base image {image!r} (must pin tag or @sha256 digest)"
        tag = image.rsplit(":", 1)[1].lower()
        if tag in ("", "latest"):
            return f"mutable base image tag {image!r} (must not use :latest)"

    if env.declared_startup_timeout <= 0:
        return f"declared_startup_timeout must be positive, got {env.declared_startup_timeout}"

    return None


def _extract_unique_envs(tasks: list[TaskSpec]) -> list[UniqueEnvSpec]:
    by_digest: dict[str, UniqueEnvSpec] = {}
    for task in tasks:
        if task.dockerfile is None or task.env_digest is None:
            continue
        timeout = task.declared_startup_timeout if task.declared_startup_timeout is not None else DEFAULT_STARTUP_TIMEOUT
        existing = by_digest.get(task.env_digest)
        if existing is None or timeout < existing.declared_startup_timeout:
            by_digest[task.env_digest] = UniqueEnvSpec(
                env_digest=task.env_digest,
                dockerfile=task.dockerfile,
                declared_startup_timeout=timeout,
            )
    return list(by_digest.values())


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


@dataclass(frozen=True)
class _PartitionedEnvBuilds:
    all_results: list[EnvBuildResult]
    ready: list[EnvBuildResult]
    failed: list[EnvBuildResult]


def _build_and_partition_envs(
    unique_envs: list[UniqueEnvSpec],
    *,
    builder: EnvBuilder,
    build_mode: ExecutionMode,
    push_ghcr: bool,
) -> _PartitionedEnvBuilds:
    static_ok: list[UniqueEnvSpec] = []
    static_failed: list[EnvBuildResult] = []
    for env in unique_envs:
        err = static_check_dockerfile(env)
        if err is not None:
            static_failed.append(
                EnvBuildResult(
                    env_digest=env.env_digest,
                    status="static_failed",
                    build_seconds=0.0,
                    startup_seconds=0.0,
                    declared_startup_timeout=env.declared_startup_timeout,
                    error=err,
                )
            )
        else:
            static_ok.append(env)

    build_results: list[EnvBuildResult] = []
    if build_mode == ExecutionMode.PERMISSIVE or not static_failed:
        for env in static_ok:
            res = builder.build_and_time(env, push_ghcr=push_ghcr)
            if (
                res.status == "ready"
                and res.declared_startup_timeout < res.startup_seconds * STARTUP_TIMEOUT_SAFETY_FACTOR
            ):
                res = EnvBuildResult(
                    env_digest=res.env_digest,
                    status="timeout_undersized",
                    build_seconds=res.build_seconds,
                    startup_seconds=res.startup_seconds,
                    declared_startup_timeout=res.declared_startup_timeout,
                    ghcr_uri=res.ghcr_uri,
                    error=(
                        f"declared_startup_timeout={res.declared_startup_timeout} < "
                        f"1.5x measured startup={res.startup_seconds}"
                    ),
                )
            build_results.append(res)

    all_results = [*build_results, *static_failed]
    ready = [r for r in build_results if r.status == "ready"]
    failed = [r for r in all_results if r.status != "ready"]
    return _PartitionedEnvBuilds(all_results=all_results, ready=ready, failed=failed)


def run_build_env(
    *,
    db: AtlasDb,
    store: ObjectStore,
    builder: EnvBuilder,
    source_id: str,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    build_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    push_ghcr: bool = False,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> StageReceipt:
    """Execute Stage 5 (build_env) atomically for a single source."""
    with db.stage_lease(
        source_id=source_id,
        stage=StageName.BUILD_ENV,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=BUILD_ENV_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source_id, StageName.BUILD_ENV):
            return existing

        dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
        if dedup is None or dedup.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid dedup receipt required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        tasks = [TaskSpec.from_row(r) for r in raw_rows]
        unique_envs = _extract_unique_envs(tasks)
        input_pin = {
            "dedup_receipt_id": str(dedup.receipt_id),
            "build_mode": build_mode.value,
            "push_ghcr": push_ghcr,
        }

        if not unique_envs:
            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source_id,
                    stage=StageName.BUILD_ENV,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=input_pin,
                    output_ref={
                        "disposition": "pass",
                        "kind": "image_free",
                        "build_mode": build_mode.value,
                        "unique_envs": 0,
                        "passed_envs": 0,
                        "failed_envs": 0,
                        "retained_tasks": len(tasks),
                        "dropped_tasks": 0,
                        "dropped_task_ids": [],
                    },
                )
                tx.release_source_lock(lock)
            return receipt

        partitioned = _build_and_partition_envs(
            unique_envs,
            builder=builder,
            build_mode=build_mode,
            push_ghcr=push_ghcr,
        )
        all_results, ready, failed = partitioned.all_results, partitioned.ready, partitioned.failed
        ready_digests = {r.env_digest for r in ready}
        dropped_task_ids = sorted(
            t.task_id for t in tasks if t.env_digest is not None and t.env_digest not in ready_digests
        )
        retained_count = len(tasks) - len(dropped_task_ids)

        builds_path = str(
            StoragePath.parse(storage_root) / "envs" / slug(source_id) / str(run_id) / "env-builds.parquet"
        )
        builds_uri, builds_sha256 = store.write_parquet_immutable(builds_path, [r.to_row() for r in all_results])

        if (build_mode == ExecutionMode.STRICT and failed) or retained_count == 0:
            only_timeout = bool(failed) and all(r.status == "timeout_undersized" for r in failed)
            reason = "environment-timeout-undersized" if only_timeout else "environment-build-failed"
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.BUILD_ENV,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "kind": "daytona_builds",
                    "build_mode": build_mode.value,
                    "unique_envs": len(unique_envs),
                    "passed_envs": len(ready),
                    "failed_envs": len(failed),
                    "retained_tasks": 0,
                    "env_builds_uri": builds_uri,
                    "env_builds_sha256": builds_sha256,
                },
                exclusion_reason=reason,
            )

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.BUILD_ENV,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "disposition": "pass",
                    "kind": "daytona_builds",
                    "build_mode": build_mode.value,
                    "unique_envs": len(unique_envs),
                    "passed_envs": len(ready),
                    "failed_envs": len(failed),
                    "retained_tasks": retained_count,
                    "dropped_tasks": len(dropped_task_ids),
                    "dropped_task_ids": dropped_task_ids,
                    "p50_build_seconds": _percentile([r.build_seconds for r in ready], 50.0),
                    "max_build_seconds": max((r.build_seconds for r in ready), default=0.0),
                    "max_startup_seconds": max((r.startup_seconds for r in ready), default=0.0),
                    "env_builds_uri": builds_uri,
                    "env_builds_sha256": builds_sha256,
                },
            )
            tx.revoke_downstream_if_output_changed(
                source_id=source_id,
                by_stage=StageName.BUILD_ENV,
                stages=DOWNSTREAM_CASCADE[StageName.BUILD_ENV],
                output_key="env_builds_sha256",
                new_value=builds_sha256,
            )
            tx.release_source_lock(lock)
        return receipt
