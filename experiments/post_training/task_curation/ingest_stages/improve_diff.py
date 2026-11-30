# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve conservation machinery: row partition, per-row diffs, fail-closed checks.

Every old row is accounted for exactly once (DESIGN section 4.2):

    rows(served)   = kept_unchanged + kept_improved + dropped_ruled
    rows(candidate) = kept_unchanged + kept_improved

The partition is computed from stored bytes — the per-row task document digest — never
from semantic identity alone. A candidate row that the served pin does not carry is a
conservation violation (a new population is not an improvement of this source); a served
row that disappears without a ruling is a conservation violation. A changed row's
differing field paths must stay inside its change class's allowed prefixes.
"""

import json
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field
from taskcompendium.identity import canonical_sha256
from zephyr.readers import load_parquet

from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange

ROW_LOCATOR_COLUMN = "locator"
"""The normalized-shard column carrying the row locator (``Source.row``)."""

TASK_COLUMN = "normalized"
"""The normalized-shard column carrying the row's TaskSpec document."""


class RowChange(StrEnum):
    UNCHANGED = "unchanged"
    IMPROVED = "improved"
    DROPPED_RULED = "dropped-ruled"


class RowDiff(BaseModel):
    """One row's conservation record across the served and candidate releases."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_locator: str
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
    """Partition the served and candidate rows and enforce conservation; fail closed."""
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


def rows_from_parquet(uri: str) -> dict[str, dict]:
    """The row-locator → TaskSpec-document map of one normalized population shard."""
    rows: dict[str, dict] = {}
    for row in load_parquet(uri):
        task = row[TASK_COLUMN]
        rows[row[ROW_LOCATOR_COLUMN]] = task if isinstance(task, dict) else json.loads(task)
    return rows


def ruled_survivors(manifest: RowDiffManifest, ruled: set[str]) -> tuple[str, ...]:
    """The ruled locators that survive into the candidate; a ruling must drop its row."""
    kept = {row.row_locator for row in manifest.rows if row.change is not RowChange.DROPPED_RULED}
    return tuple(sorted(ruled & kept))
