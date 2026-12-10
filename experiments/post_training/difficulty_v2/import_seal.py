# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import scored outcomes from one checksum-pinned compact frozen seal, without ledger scans."""

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, BinaryIO, Literal

from finestore.rl.difficulty import DifficultyGap
from iris.cluster.client.job_info import get_job_info
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.cluster_config import data_buckets, get_bucket_location
from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import case, func, select
from sqlalchemy.engine import Connection
from taskcompendium.identity import canonical_sha256
from taskcompendium.task_key import TaskKey

from experiments.post_training.difficulty_v2.db import IMPORTS, PANELS, TRIALS, DifficultyDb, panel_values, trial_values
from experiments.post_training.difficulty_v2.models import (
    Cell,
    CellOrigin,
    FrozenOrigin,
    GapCount,
    Panel,
    Trial,
    TrialStatus,
)

MAX_MANIFEST_BYTES = 1024 * 1024
ATTEMPTS_FILE = "attempts.jsonl"
IMPORT_BATCH_SIZE = 1000


class SealedFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class FrozenManifest(BaseModel):
    """The frozen v17b compact-file manifest; ledger pointers are deliberately unused."""

    schema_version: Literal[1]
    snapshot_id: str = Field(pattern=r"^[a-f0-9]{64}$")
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
    task_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    solver: str
    solver_protocol_id: str
    registry_revision: str
    queue_sha256: str | None
    reward: float = Field(ge=0, le=1)
    recorded_at: AwareDatetime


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


@dataclass(frozen=True)
class PanelImport:
    panel: Panel
    rows: list[dict[str, Any]]


def staged_panels(frozen: FrozenSeal) -> Iterator[PanelImport]:
    """Project frozen outcome identities and ordering into validated SQL row values."""
    manifest = frozen.manifest
    groups: dict[FrozenOrigin, dict[str, list[ScoredOutcome]]] = defaultdict(lambda: defaultdict(list))
    for outcome in frozen.outcomes:
        origin = FrozenOrigin(
            manifest.snapshot_id, outcome.solver_protocol_id, outcome.registry_revision, outcome.queue_sha256
        )
        groups[origin][outcome.source_id].append(outcome)
    for origin, sources in groups.items():
        for source_id, outcomes in sources.items():
            members: dict[str, str] = {}
            for row in outcomes:
                prior = members.setdefault(row.task_id, row.task_sha256)
                if prior != row.task_sha256:
                    raise ValueError("One frozen task identity has conflicting task hashes")
            inventory = sorted(members.items())
            tasks_digest = canonical_sha256({"frozen_tasks": inventory})
            identifier = canonical_sha256(
                {
                    "snapshot_id": manifest.snapshot_id,
                    "source_id": source_id,
                    "tasks_sha256": tasks_digest,
                    "protocol_id": origin.protocol_id,
                    "registry_revision": origin.registry_revision,
                    "queue_sha256": origin.queue_sha256,
                }
            )
            panel = Panel(
                identifier,
                source_id,
                tasks_digest,
                len(members),
                None,
                tuple(TaskKey(source_id, task_id) for task_id, _ in inventory),
                origin,
            )
            indices: dict[tuple[str, str], int] = defaultdict(int)
            values = []
            for row in sorted(outcomes, key=lambda row: (row.recorded_at, row.attempt_id)):
                identity = (row.task_id, row.solver)
                idx = indices[identity]
                indices[identity] += 1
                fingerprint = canonical_sha256(
                    {
                        "snapshot_id": manifest.snapshot_id,
                        "solver": row.solver,
                        "protocol_id": row.solver_protocol_id,
                    }
                )
                trial = Trial(
                    identifier,
                    TaskKey(source_id, row.task_id),
                    row.solver,
                    fingerprint,
                    idx,
                    TrialStatus.SCORED,
                    row.reward,
                    None,
                    str(StoragePath.parse(frozen.manifest_uri).parent / ATTEMPTS_FILE),
                    manifest.files[ATTEMPTS_FILE].sha256,
                    0,
                    0,
                    0,
                    row.attempt_id,
                )
                values.append(trial_values(trial, row.recorded_at))
            yield PanelImport(panel, values)


def import_seal(db: DifficultyDb, frozen: FrozenSeal) -> dict[str, Any]:
    """Archive every scored outcome idempotently, preserving identity without claiming Atlas population equivalence."""
    manifest = frozen.manifest
    expected = manifest.summary["outcomes"]["scored"]
    if len(frozen.outcomes) != expected:
        raise ValueError("Incomplete scored outcome archive")
    # Validate and stage all panel batches before issuing any database writes.
    batches = list(staged_panels(frozen))
    with db.engine.begin() as conn:
        existing_rows = (
            conn.execute(select(IMPORTS).where(IMPORTS.c.snapshot_id == manifest.snapshot_id)).mappings().all()
        )
        if existing_rows:
            existing = existing_rows[0]
            if (existing["manifest_uri"], existing["manifest_sha256"], existing["scored_count"]) != (
                frozen.manifest_uri,
                frozen.manifest_sha256,
                expected,
            ):
                raise ValueError("Frozen import receipt conflicts with existing content")
        else:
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
        before = conn.execute(
            select(func.count())
            .select_from(TRIALS.join(PANELS))
            .where(PANELS.c.origin_snapshot_id == manifest.snapshot_id)
        ).scalar_one()
        if before < expected:
            for batch in batches:
                conn.execute(
                    db.conflict_insert(conn, PANELS)
                    .values(**panel_values(batch.panel, db.now()))
                    .on_conflict_do_nothing()
                )
                for start in range(0, len(batch.rows), IMPORT_BATCH_SIZE):
                    conn.execute(
                        db.conflict_insert(conn, TRIALS).on_conflict_do_nothing(),
                        batch.rows[start : start + IMPORT_BATCH_SIZE],
                    )
        actual = conn.execute(
            select(func.count())
            .select_from(TRIALS.join(PANELS))
            .where(PANELS.c.origin_snapshot_id == manifest.snapshot_id)
        ).scalar_one()
        if actual != expected:
            raise ValueError("Imported SQL outcome count differs from the frozen seal")
    return {
        "snapshot_id": manifest.snapshot_id,
        "scored_outcomes": expected,
        "inserted_outcomes": actual - before,
        "manifest_sha256": frozen.manifest_sha256,
    }


def imported_cells(conn: Connection, snapshot_id: str) -> list[Cell]:
    """Aggregate the historical archive in SQL, without promoting it into an admitted measurement."""
    rows = conn.execute(
        select(
            PANELS.c.source_id,
            TRIALS.c.solver_id,
            func.count(func.distinct(TRIALS.c.task_key)).label("tasks"),
            func.count().label("attempts"),
            func.sum(case((TRIALS.c.reward == 1.0, 1), else_=0)).label("solved"),
            func.avg(TRIALS.c.reward).label("mean_reward"),
            func.max(TRIALS.c.created_at).label("updated_at"),
        )
        .select_from(TRIALS.join(PANELS))
        .where(PANELS.c.origin_snapshot_id == snapshot_id)
        .group_by(PANELS.c.source_id, TRIALS.c.solver_id)
        .order_by(PANELS.c.source_id, TRIALS.c.solver_id)
    ).mappings()
    return [
        Cell(
            "frozen-history-v1",
            row["source_id"],
            row["solver_id"],
            row["tasks"],
            row["tasks"],
            row["attempts"],
            row["solved"],
            0,
            0,
            row["mean_reward"],
            (GapCount(DifficultyGap.NO_QUALIFIED_MEASUREMENT_RECORDED, row["attempts"]),),
            row["updated_at"].isoformat(),
            0,
            CellOrigin.FROZEN_ARCHIVE,
        )
        for row in rows
    ]
