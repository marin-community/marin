# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 5: build_env (static Dockerfile checks + Daytona build & startup timeout validation)."""

import math
import re
from dataclasses import asdict, dataclass
from typing import Protocol
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    PrerequisiteMissingError,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

ENV_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/envs"
STARTUP_TIMEOUT_SAFETY_FACTOR = 1.5
DEFAULT_STARTUP_TIMEOUT = 60.0
_FROM_RE = re.compile(r"^\s*FROM\s+(?:--platform=\S+\s+)?(?P<image>\S+)", re.IGNORECASE)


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
    ghcr_uri: str | None = None
    error: str | None = None

    def to_row(self) -> dict[str, object]:
        return asdict(self)


class EnvBuilder(Protocol):
    """Builds a unique Dockerfile on Daytona (and optionally pushes to GHCR)."""

    def build_and_time(
        self,
        env: UniqueEnvSpec,
        *,
        push_ghcr: bool = False,
    ) -> EnvBuildResult: ...


def static_check_dockerfile(env: UniqueEnvSpec) -> str | None:
    """Validate Dockerfile syntax, pinned base images, and forbidden options.

    Returns an error string if invalid, or None if valid.
    """
    lines = [line.strip() for line in env.dockerfile.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        return "empty Dockerfile"

    from_images: list[str] = []
    for line in lines:
        if "--privileged" in line:
            return "forbidden --privileged flag in Dockerfile"
        match = _FROM_RE.match(line)
        if match:
            from_images.append(match.group("image"))

    if not from_images:
        return "Dockerfile missing FROM instruction"

    for image in from_images:
        if image.lower() == "scratch":
            continue
        if "@sha256:" in image:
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


def _commit_env_exclusion(
    *,
    db: AtlasDb,
    lock: object,
    source_id: str,
    dedup_receipt_id: UUID,
    stage_commit_sha: str,
    build_mode: ExecutionMode,
    push_ghcr: bool,
    reason: str,
    evidence_uri: str,
    evidence_sha256: str,
    unique_envs: int,
    passed_envs: int,
    failed_envs: int,
) -> StageReceipt:
    with db.transaction() as tx:
        receipt = tx.insert_stage_receipt(
            source_id=source_id,
            stage=StageName.BUILD_ENV,
            stage_commit_sha=stage_commit_sha,
            input_pin={
                "dedup_receipt_id": str(dedup_receipt_id),
                "build_mode": build_mode.value,
                "push_ghcr": push_ghcr,
            },
            output_ref={
                "disposition": "failed",
                "kind": "daytona_builds",
                "build_mode": build_mode.value,
                "exclusion_reason": reason,
                "unique_envs": unique_envs,
                "passed_envs": passed_envs,
                "failed_envs": failed_envs,
                "retained_tasks": 0,
                "env_builds_uri": evidence_uri,
                "env_builds_sha256": evidence_sha256,
            },
        )
        tx.set_source_status(source_id, SourceStatus.EXCLUDED, exclusion_reason=reason)
        tx.release_source_lock(lock)  # type: ignore[arg-type]
    return receipt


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
) -> StageReceipt:
    """Execute Stage 5 (build_env) atomically for a single source."""
    lock = db.acquire_source_lock(
        source_id=source_id,
        stage=StageName.BUILD_ENV,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=3600,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=3600):
            if existing := db.get_valid_receipt(source_id, StageName.BUILD_ENV):
                db.release_source_lock(lock)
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

            if not unique_envs:
                with db.transaction() as tx:
                    receipt = tx.insert_stage_receipt(
                        source_id=source_id,
                        stage=StageName.BUILD_ENV,
                        stage_commit_sha=stage_commit_sha,
                        input_pin={
                            "dedup_receipt_id": str(dedup.receipt_id),
                            "build_mode": build_mode.value,
                            "push_ghcr": push_ghcr,
                        },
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
            ready_digests = {r.env_digest for r in ready}

            dropped_task_ids = sorted(
                t.task_id for t in tasks if t.env_digest is not None and t.env_digest not in ready_digests
            )
            retained_count = len(tasks) - len(dropped_task_ids)

            builds_uri, builds_sha256 = store.write_parquet_immutable(
                f"{ENV_BUCKET_PREFIX}/{slug(source_id)}/{run_id}/env-builds.parquet",
                [r.to_row() for r in all_results],
            )

            if (build_mode == ExecutionMode.STRICT and failed) or retained_count == 0:
                only_timeout = bool(failed) and all(r.status == "timeout_undersized" for r in failed)
                reason = "environment-timeout-undersized" if only_timeout else "environment-build-failed"
                return _commit_env_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source_id,
                    dedup_receipt_id=dedup.receipt_id,
                    stage_commit_sha=stage_commit_sha,
                    build_mode=build_mode,
                    push_ghcr=push_ghcr,
                    reason=reason,
                    evidence_uri=builds_uri,
                    evidence_sha256=builds_sha256,
                    unique_envs=len(unique_envs),
                    passed_envs=len(ready),
                    failed_envs=len(failed),
                )

            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source_id,
                    stage=StageName.BUILD_ENV,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "dedup_receipt_id": str(dedup.receipt_id),
                        "build_mode": build_mode.value,
                        "push_ghcr": push_ghcr,
                    },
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
                    stages=(
                        StageName.RUNTIME_CHECK,
                        StageName.DECONTAMINATE,
                        StageName.COMMIT_DB,
                    ),
                    output_key="env_builds_sha256",
                    new_value=builds_sha256,
                )
                tx.release_source_lock(lock)
            return receipt
    except Exception:
        db.release_source_lock(lock)
        raise
