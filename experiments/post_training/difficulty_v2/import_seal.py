# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import scored outcomes from one checksum-pinned compact frozen seal, without ledger scans."""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, BinaryIO, Literal

from finestore.schema import SHA256_PATTERN
from iris.cluster.client.job_info import get_job_info
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.cluster_config import data_buckets, get_bucket_location
from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import case, func, select
from sqlalchemy.engine import Connection

from experiments.post_training.difficulty_v2.db import FROZEN_OUTCOMES, IMPORTS, DifficultyDb

MAX_MANIFEST_BYTES = 1024 * 1024
ATTEMPTS_FILE = "attempts.jsonl"
IMPORT_BATCH_SIZE = 1000


class SealedFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    bytes: int = Field(ge=0)
    sha256: str = Field(pattern=SHA256_PATTERN)


class FrozenManifest(BaseModel):
    """The frozen v17b compact-file manifest; ledger pointers are deliberately unused."""

    schema_version: Literal[1]
    snapshot_id: str = Field(pattern=SHA256_PATTERN)
    sealed_at: AwareDatetime
    files: dict[str, SealedFile]
    summary: dict[str, Any]


class ScoredOutcome(BaseModel):
    """Exact fields needed from a compact attempts row; other event fields remain in the pinned file."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    outcome: Literal["scored"]
    attempt_id: str = Field(min_length=1)
    source_id: str
    task_id: str
    task_sha256: str = Field(pattern=SHA256_PATTERN)
    solver: str
    solver_protocol_id: str
    registry_revision: str
    queue_sha256: str | None
    reward: float = Field(ge=0, le=1)
    recorded_at: AwareDatetime

    @field_validator("recorded_at")
    @classmethod
    def _utc_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


@dataclass(frozen=True)
class FrozenSeal:
    manifest: FrozenManifest
    manifest_uri: str
    manifest_sha256: str
    outcomes: tuple[ScoredOutcome, ...]


def read_frozen_seal(manifest_uri: str, *, expected_sha256: str | None = None) -> FrozenSeal:
    """Read only the manifest and its one compact attempts file. Run inside a regional worker."""
    location = StoragePath.parse(manifest_uri)
    if location.scheme in {"gs", "s3"}:
        worker = get_job_info()
        if sys.platform != "linux" or worker is None or worker.worker_region is None:
            raise ValueError("Remote seal import requires a regional Linux Iris worker")
        region = (
            get_bucket_location(manifest_uri)
            if location.scheme == "gs"
            else data_buckets()[location.netloc].signing_region
        )
        if region is None or worker.worker_region.lower() != region.lower():
            raise ValueError("Seal bucket and Iris worker regions differ")
    elif location.scheme not in {"file", None}:
        raise ValueError("Unsupported frozen seal storage scheme")
    fs, path = filesystem_for(manifest_uri)
    with fs.open(path, "rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("Frozen manifest exceeds the bounded metadata size")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ValueError("Frozen manifest SHA-256 mismatch")
    manifest = FrozenManifest.model_validate_json(raw)
    attempts_uri = str(StoragePath.parse(manifest_uri).parent / ATTEMPTS_FILE)
    fs, path = filesystem_for(attempts_uri)
    with fs.open(path, "rb") as stream:
        outcomes = read_outcomes(stream, manifest.files[ATTEMPTS_FILE])
    if len(outcomes) != manifest.summary["outcomes"]["scored"]:
        raise ValueError("Scored outcome count differs from the frozen seal summary")
    return FrozenSeal(manifest, manifest_uri, digest, outcomes)


def read_outcomes(stream: BinaryIO, reference: SealedFile) -> tuple[ScoredOutcome, ...]:
    """Hash the complete compact file while retaining only scored records in memory."""
    digest, size = hashlib.sha256(), 0
    outcomes = []
    identities: set[str] = set()
    for line in stream:
        digest.update(line)
        size += len(line)
        if not line.strip():
            continue
        row = json.loads(line)
        if row["outcome"] != "scored":
            continue
        outcome = ScoredOutcome.model_validate(row)
        if outcome.attempt_id in identities:
            raise ValueError(f"Duplicate frozen attempt identity: {outcome.attempt_id}")
        identities.add(outcome.attempt_id)
        outcomes.append(outcome)
    if size != reference.bytes or digest.hexdigest() != reference.sha256:
        raise ValueError("Compact attempts file failed size/SHA-256 verification")
    return tuple(outcomes)


def _validate_task_versions(outcomes: tuple[ScoredOutcome, ...]) -> None:
    task_hashes: dict[tuple[str, str, str | None, str, str], str] = {}
    for outcome in outcomes:
        task = (
            outcome.solver_protocol_id,
            outcome.registry_revision,
            outcome.queue_sha256,
            outcome.source_id,
            outcome.task_id,
        )
        if task_hashes.setdefault(task, outcome.task_sha256) != outcome.task_sha256:
            raise ValueError("One frozen task identity has conflicting task hashes")


def import_seal(db: DifficultyDb, frozen: FrozenSeal) -> dict[str, Any]:
    """Archive every scored outcome idempotently, preserving identity without claiming Atlas population equivalence."""
    manifest = frozen.manifest
    expected = manifest.summary["outcomes"]["scored"]
    if len(frozen.outcomes) != expected:
        raise ValueError("Incomplete scored outcome archive")
    if len({outcome.attempt_id for outcome in frozen.outcomes}) != expected:
        raise ValueError("Duplicate frozen attempt identity")
    _validate_task_versions(frozen.outcomes)
    count_outcomes = (
        select(func.count()).select_from(FROZEN_OUTCOMES).where(FROZEN_OUTCOMES.c.snapshot_id == manifest.snapshot_id)
    )
    with db.engine.begin() as conn:
        conn.execute(
            db.conflict_insert(conn, IMPORTS)
            .values(
                snapshot_id=manifest.snapshot_id,
                manifest_uri=frozen.manifest_uri,
                manifest_sha256=frozen.manifest_sha256,
                scored_count=expected,
                created_at=db.now(),
            )
            .on_conflict_do_nothing()
        )
        existing = conn.execute(select(IMPORTS).where(IMPORTS.c.snapshot_id == manifest.snapshot_id)).mappings().one()
        if (existing["manifest_uri"], existing["manifest_sha256"], existing["scored_count"]) != (
            frozen.manifest_uri,
            frozen.manifest_sha256,
            expected,
        ):
            raise ValueError("Frozen import receipt conflicts with existing content")
        before = conn.execute(count_outcomes).scalar_one()
        if before < expected:
            for start in range(0, expected, IMPORT_BATCH_SIZE):
                conn.execute(
                    db.conflict_insert(conn, FROZEN_OUTCOMES).on_conflict_do_nothing(),
                    [
                        {"snapshot_id": manifest.snapshot_id, **outcome.model_dump(exclude={"outcome"})}
                        for outcome in frozen.outcomes[start : start + IMPORT_BATCH_SIZE]
                    ],
                )
        actual = conn.execute(count_outcomes).scalar_one()
        if actual != expected:
            raise ValueError("Imported SQL outcome count differs from the frozen seal")
    return {
        "snapshot_id": manifest.snapshot_id,
        "scored_outcomes": expected,
        "inserted_outcomes": actual - before,
        "manifest_sha256": frozen.manifest_sha256,
    }


def historical_manifest(conn: Connection, snapshot_id: str) -> dict[str, Any]:
    """Summarize the archived scores under their original measurement contexts."""
    receipt = dict(conn.execute(select(IMPORTS).where(IMPORTS.c.snapshot_id == snapshot_id)).mappings().one())
    created_at = receipt["created_at"]
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    receipt["created_at"] = created_at.astimezone(UTC).isoformat()
    outcome = FROZEN_OUTCOMES.c
    identity = (outcome.source_id, outcome.solver, outcome.solver_protocol_id, outcome.registry_revision)
    rows = conn.execute(
        select(
            *identity,
            outcome.queue_sha256,
            func.count(func.distinct(outcome.task_id)).label("scored_tasks"),
            func.count().label("scored_attempts"),
            func.count(case((outcome.reward == 1.0, 1))).label("solved_attempts"),
            func.avg(outcome.reward).label("mean_reward"),
        )
        .where(outcome.snapshot_id == snapshot_id)
        .group_by(*identity, outcome.queue_sha256)
        .order_by(*identity, outcome.queue_sha256.nulls_first())
    ).mappings()
    groups = [{**row, "observed_pass_rate": row["solved_attempts"] / row["scored_attempts"]} for row in rows]
    if sum(group["scored_attempts"] for group in groups) != receipt["scored_count"]:
        raise ValueError("Historical SQL archive no longer matches its immutable import receipt")
    return {"imported_from": receipt, "groups": groups}
