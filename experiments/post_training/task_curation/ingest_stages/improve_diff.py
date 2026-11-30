# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve conservation machinery: row partition, per-row diffs, fail-closed checks.

Every old row is accounted for exactly once (DESIGN section 4.2):

    rows(served)   = kept_unchanged + kept_improved + dropped_ruled
    rows(candidate) = kept_unchanged + kept_improved

Rows key by the stable TaskSpec identity the task documents themselves carry — never by
the positional parquet locator, which shifts at any dropped row (a 623→621 candidate
misaligns every row after the first drop). The partition is computed from stored bytes —
the per-row task document digest — never from semantic identity alone. A candidate row
that the served pin does not carry is a conservation violation (a new population is not an
improvement of this source); a served row that disappears without a ruling is a
conservation violation. A changed row's differing field paths must stay inside its change
class's allowed prefixes.
"""

import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.identity import canonical_sha256
from zephyr.readers import load_parquet

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob
from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    GIT_REVISION,
    ImprovementChange,
    IngestMode,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

ROW_LOCATOR_COLUMN = "locator"
"""The normalized-shard column carrying the row's positional parquet locator."""

TASK_COLUMN = "normalized"
"""The normalized-shard column carrying the row's TaskSpec document."""

ID_COLUMN = "id"
"""The staged release parquet's row-id column; the TaskSpec document carries the same id."""


class RowChange(StrEnum):
    UNCHANGED = "unchanged"
    IMPROVED = "improved"
    DROPPED_RULED = "dropped-ruled"


class RowDiff(BaseModel):
    """One row's conservation record across the served and candidate releases."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_locator: str
    """The row's stable TaskSpec identity — the id both pins' documents carry."""
    change: RowChange
    served_digest: str | None = None
    candidate_digest: str | None = None
    changed_paths: tuple[str, ...] = ()
    change_class: ImprovementChange | None = None


class RowDiffManifest(BaseModel):
    """The measured partition of one improve execution (DESIGN section 4.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    served_count: int = Field(ge=0)
    candidate_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
    improved_count: int = Field(ge=0)
    dropped_count: int = Field(ge=0)
    rows: tuple[RowDiff, ...]


def task_digest(task: Mapping) -> str:
    """The stored-byte identity of one row's task document."""
    return canonical_sha256(task)


def changed_paths(old: Mapping, new: Mapping, prefix: str = "") -> tuple[str, ...]:
    """The dotted TaskSpec paths where two task documents differ (leaf-level)."""
    paths: list[str] = []
    for key in sorted(set(old) | set(new)):
        path = f"{prefix}.{key}" if prefix else key
        left, right = old.get(key), new.get(key)
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            paths.extend(changed_paths(left, right, path))
        elif left != right:
            paths.append(path)
    return tuple(paths)


def _allow_path(change: ImprovementChange, path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + ".") for prefix in ALLOWED_FIELD_PREFIXES[change])


def assert_allowed_fields(change: ImprovementChange, paths: tuple[str, ...]) -> None:
    """Fail closed when a changed row leaves its class's allowed changed fields."""
    if not paths:
        return
    if not ALLOWED_FIELD_PREFIXES[change]:
        raise ValueError(
            f"CHANGE_CLASS_REFUSED: {change.value} changes no TaskSpec fields, but a row differs at {paths}"
        )
    escaped = tuple(path for path in paths if not _allow_path(change, path))
    if escaped:
        raise ValueError(
            f"CHANGE_CLASS_REFUSED: {change.value} may not change {escaped}; "
            f"allowed field prefixes are {ALLOWED_FIELD_PREFIXES[change]}"
        )


def partition(
    served: Mapping[str, Mapping],
    candidate: Mapping[str, Mapping],
    ruled: set[str],
) -> RowDiffManifest:
    """Partition the served and candidate rows and enforce conservation; fail closed.

    Both maps key by the rows' stable TaskSpec identity (``rows_from_parquet`` /
    ``release_rows``) and ``ruled`` holds served-pin identities translated from the ruled
    document's positional locators.
    """
    rows: list[RowDiff] = []
    for locator in sorted(served):
        served_digest = task_digest(served[locator])
        candidate_task = candidate.get(locator)
        if candidate_task is None:
            if locator not in ruled:
                raise ValueError(f"CONSERVATION_VIOLATION: served row {locator} disappeared without a ruled exclusion")
            rows.append(RowDiff(row_locator=locator, change=RowChange.DROPPED_RULED, served_digest=served_digest))
            continue
        candidate_digest = task_digest(candidate_task)
        if candidate_digest == served_digest:
            rows.append(
                RowDiff(
                    row_locator=locator,
                    change=RowChange.UNCHANGED,
                    served_digest=served_digest,
                    candidate_digest=candidate_digest,
                )
            )
            continue
        rows.append(
            RowDiff(
                row_locator=locator,
                change=RowChange.IMPROVED,
                served_digest=served_digest,
                candidate_digest=candidate_digest,
                changed_paths=changed_paths(served[locator], candidate_task),
            )
        )
    for locator in sorted(set(candidate) - set(served)):
        raise ValueError(
            f"CONSERVATION_VIOLATION: candidate row {locator} is new — a new population is "
            "not an improvement of this source"
        )
    unchanged = sum(row.change is RowChange.UNCHANGED for row in rows)
    improved = sum(row.change is RowChange.IMPROVED for row in rows)
    dropped = sum(row.change is RowChange.DROPPED_RULED for row in rows)
    if len(served) != unchanged + improved + dropped:
        raise ValueError("CONSERVATION_VIOLATION: the served population does not partition")
    if len(candidate) != unchanged + improved:
        raise ValueError("CONSERVATION_VIOLATION: the candidate population does not partition")
    return RowDiffManifest(
        served_count=len(served),
        candidate_count=len(candidate),
        unchanged_count=unchanged,
        improved_count=improved,
        dropped_count=dropped,
        rows=tuple(rows),
    )


class ShardRows(NamedTuple):
    """One normalized population shard's rows keyed by stable TaskSpec identity.

    ``by_identity`` maps the TaskSpec's own stable id to its document; the id is what both
    pins' documents carry and survives releases that drop rows. ``locator_identities``
    cross-maps the shard's positional parquet locator to that id — the ruled-exclusion
    document binds served-pin positional locators, so the improve diff translates them
    through the served side.
    """

    by_identity: dict[str, dict]
    locator_identities: dict[str, str]


def _stable_identity(document: Mapping, positional: str, source: str) -> str:
    identity = document.get("id") if isinstance(document, Mapping) else None
    if not isinstance(identity, str) or not identity:
        raise ValueError(f"ROW_IDENTITY_MISSING: the row at {positional} in {source} carries no stable TaskSpec id")
    return identity


def rows_from_parquet(uri: str) -> ShardRows:
    """One normalized population shard's rows, keyed by stable TaskSpec identity; fail closed.

    A row whose document carries no id, or two rows carrying the same id, refuses — the
    conservation partition cannot account for rows it cannot name.
    """
    by_identity: dict[str, dict] = {}
    locator_identities: dict[str, str] = {}
    first_positions: dict[str, str] = {}
    for row in load_parquet(uri):
        positional = row[ROW_LOCATOR_COLUMN]
        task = row[TASK_COLUMN]
        document = task if isinstance(task, dict) else json.loads(task)
        identity = _stable_identity(document, str(positional), uri)
        if identity in by_identity:
            raise ValueError(
                f"ROW_IDENTITY_DUPLICATE: {identity} appears at {first_positions[identity]} "
                f"and {positional} in {uri}"
            )
        by_identity[identity] = document
        locator_identities[str(positional)] = identity
        first_positions[identity] = str(positional)
    return ShardRows(by_identity, locator_identities)


def release_rows(uri: str) -> dict[str, dict]:
    """One staged candidate release parquet's rows, keyed by stable TaskSpec identity.

    The candidate pin's bytes are the staged release documents themselves (DESIGN section
    2.1 step 1): each row's serialized TaskSpec must match its recorded content hash, and
    the document's own id must equal the release's row id. Missing or duplicate identities
    refuse.
    """
    rows: dict[str, dict] = {}
    for record in load_parquet(uri):
        serialized = record[TASK_SPEC_COLUMN]
        if not isinstance(serialized, str):
            raise ValueError(f"ROW_IDENTITY_MISSING: the release row at {record.get(ID_COLUMN)!r} carries no TaskSpec")
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        recorded = record[TASK_SHA256_COLUMN]
        if digest != recorded:
            raise ValueError(
                f"the release row {record.get(ID_COLUMN)!r} differs from its recorded content hash {recorded}"
            )
        document = json.loads(serialized)
        identity = _stable_identity(document, str(record.get(ID_COLUMN)), uri)
        if identity != record.get(ID_COLUMN):
            raise ValueError(f"the release row id {record.get(ID_COLUMN)!r} differs from its TaskSpec id {identity!r}")
        if identity in rows:
            raise ValueError(f"ROW_IDENTITY_DUPLICATE: {identity} appears twice in {uri}")
        rows[identity] = document
    return rows


class ImprovementRecord(BaseModel):
    """The sealed served→candidate record of one improve execution (DESIGN section 4.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    served_dataset_id: str
    served_revision: str = Field(pattern=GIT_REVISION)
    candidate_revision: str = Field(pattern=GIT_REVISION)
    changes: tuple[ImprovementChange, ...]
    evidence: str
    served_count: int = Field(ge=0)
    candidate_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
    improved_count: int = Field(ge=0)
    dropped_count: int = Field(ge=0)
    diff_manifest: ArtifactRef


def ruled_survivors(manifest: RowDiffManifest, ruled: set[str]) -> tuple[str, ...]:
    """The ruled locators that survive into the candidate; a ruling must drop its row."""
    kept = {row.row_locator for row in manifest.rows if row.change is not RowChange.DROPPED_RULED}
    return tuple(sorted(ruled & kept))


def improve_declare_record(job: StageJob) -> dict[str, ArtifactRef]:
    """The improve DECLARE branch: verify conservation and seal the improvement record.

    The convert stage's improve-diff manifest is the conservation proof; the declare
    stage re-verifies its equation and seals the served→candidate record that the
    landing binds beside the moved declaration pin.
    """
    policy = job.execution.policy
    if policy.mode is not IngestMode.IMPROVE or policy.improvement is None:
        raise ValueError("the improvement record requires an improve policy with a typed improvement block")
    diff_ref = job.inputs.artifacts.get("convert/improve-diff")
    if diff_ref is None:
        raise ValueError("the improve declare requires the convert stage's improve-diff manifest")
    manifest = RowDiffManifest.model_validate(read_ref(diff_ref))
    if manifest.served_count != manifest.unchanged_count + manifest.improved_count + manifest.dropped_count:
        raise ValueError(
            f"CONSERVATION_VIOLATION: the served count {manifest.served_count} does not partition into "
            f"{manifest.unchanged_count} unchanged + {manifest.improved_count} improved "
            f"+ {manifest.dropped_count} dropped"
        )
    if manifest.candidate_count != manifest.unchanged_count + manifest.improved_count:
        raise ValueError(
            f"CONSERVATION_VIOLATION: the candidate count {manifest.candidate_count} does not equal "
            f"{manifest.unchanged_count} unchanged + {manifest.improved_count} improved"
        )
    starting_ref = job.inputs.artifacts.get("starting-declarations")
    if starting_ref is None:
        raise ValueError("the improve declare requires the captured starting declaration")
    starting = read_ref(starting_ref).get(policy.source_id)
    if starting is None:
        raise ValueError("the improve declare requires the captured starting declaration")
    record = ImprovementRecord(
        source_id=policy.source_id,
        served_dataset_id=starting["dataset_id"],
        served_revision=starting["dataset_revision"],
        candidate_revision=policy.upstream.revision,
        changes=policy.improvement.changes,
        evidence=policy.improvement.evidence,
        served_count=manifest.served_count,
        candidate_count=manifest.candidate_count,
        unchanged_count=manifest.unchanged_count,
        improved_count=manifest.improved_count,
        dropped_count=manifest.dropped_count,
        diff_manifest=diff_ref,
    )
    reference = seal_manifest(record.model_dump(mode="json"), prefix_join(job.output_root, "improvement-record.json"))
    return {"improvement-record": reference}


SERVED_ROWS_DOCUMENT = "rows"
"""The served-release artifact's row-list key (a sealed JSON document, upload-compatible)."""


def served_rows(reference: ArtifactRef) -> ShardRows:
    """The served-release artifact's rows, keyed by stable TaskSpec identity; fail closed.

    The served pin's bytes stage as a sealed JSON document — one record per row carrying
    the row's positional parquet locator (the served-pin locator the ruled-exclusion
    document binds) and the row's TaskSpec document. A row without an id, or two rows with
    the same id, refuses.
    """
    document = read_ref(reference)
    rows = document.get(SERVED_ROWS_DOCUMENT)
    if not isinstance(rows, list):
        raise ValueError(f"the served-release artifact {reference.uri} carries no {SERVED_ROWS_DOCUMENT} row list")
    by_identity: dict[str, dict] = {}
    locator_identities: dict[str, str] = {}
    first_positions: dict[str, str] = {}
    for record in rows:
        positional = record.get(ROW_LOCATOR_COLUMN)
        identity = _stable_identity(record.get(TASK_COLUMN) or {}, str(positional), reference.uri)
        if identity in by_identity:
            raise ValueError(
                f"ROW_IDENTITY_DUPLICATE: {identity} appears at {first_positions[identity]} "
                f"and {positional} in {reference.uri}"
            )
        by_identity[identity] = record[TASK_COLUMN]
        locator_identities[str(positional)] = identity
        first_positions[identity] = str(positional)
    return ShardRows(by_identity, locator_identities)
