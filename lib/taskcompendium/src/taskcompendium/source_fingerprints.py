# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned source identity and advisory overlap records for catalog ingestion."""

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceLineage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    revision: str


class FingerprintSample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    task_sha256: str
    instruction_sha256: str
    instruction: str
    instruction_characters: int
    reference_sha256: str | None
    tests_sha256: str | None


class SourceFingerprint(BaseModel):
    """A census sketch plus a deterministic, bounded sample for human review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    seed: int
    task_count: int = Field(ge=0)
    within_source_duplicates: int = Field(ge=0)
    sample_sha256: str
    sample: list[FingerprintSample]
    instruction_minhash: list[int]
    instruction_hashes: list[str]
    reference_hashes: list[str]
    test_hashes: list[str]
    task_id_hashes: list[str]
    url_hashes: list[str]
    lineage: list[SourceLineage]
    inputs: dict[str, str]

    @model_validator(mode="after")
    def validate_empty_population(self) -> "SourceFingerprint":
        if self.task_count == 0 and any(
            (
                self.within_source_duplicates,
                self.sample,
                self.instruction_minhash,
                self.instruction_hashes,
                self.reference_hashes,
                self.test_hashes,
                self.task_id_hashes,
                self.url_hashes,
                self.lineage,
            )
        ):
            raise ValueError("Empty populations cannot contain task fingerprints")
        return self


class PairSimilarity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    left: str
    right: str
    rank_score: float = Field(ge=0, le=1)
    instruction_similarity: float = Field(ge=0, le=1)
    instruction_overlap: float = Field(ge=0, le=1)
    reference_overlap: float = Field(ge=0, le=1)
    test_overlap: float = Field(ge=0, le=1)
    task_id_overlap: float = Field(ge=0, le=1)
    url_overlap: float = Field(ge=0, le=1)
    shared_lineage: bool


class DuplicateLabel(StrEnum):
    DUPLICATE = "duplicate"
    PARTIAL_OVERLAP = "partial_overlap"
    DISTINCT = "distinct"


class PairVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: DuplicateLabel
    overlap_fraction: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_label_fraction(self) -> "PairVerdict":
        if self.label == DuplicateLabel.DISTINCT and self.overlap_fraction != 0:
            raise ValueError("Distinct sources have zero estimated overlap")
        if self.label == DuplicateLabel.DUPLICATE and self.overlap_fraction != 1:
            raise ValueError("Duplicate populations have complete estimated overlap")
        if self.label == DuplicateLabel.PARTIAL_OVERLAP and self.overlap_fraction == 0:
            raise ValueError("Partial overlap requires a positive estimate")
        return self


class TaskNeighbor(BaseModel):
    """Content-selected partner; identifiers are receipts, never matching keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    partner_task_id: str | None
    similarity: float
    method: Literal["exact", "statement", "lsh", "unmatched"]
    reference_match: bool | None
    tests_match: bool | None


class DirectionalOverlap(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    population: int
    sampled: int
    matched: int
    fraction: float
    ci_low: float
    ci_high: float
    exact_matched: int
    exact_fraction: float
    neighbors: list[TaskNeighbor]
    neighbor_receipts_uri: str | None = None
    neighbors_sha256: str | None = None


CURRENT_OVERLAP_VERSION: Literal["content-nn-v4"] = "content-nn-v4"


class MeasuredOverlap(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal["content-nn-v2", "content-nn-v3", "content-nn-v4"] = CURRENT_OVERLAP_VERSION
    seed: int
    sample_size: int
    left_inputs_sha256: str | None = None
    right_inputs_sha256: str | None = None
    similarity_threshold: float
    duplicate_threshold: float
    partial_threshold: float
    left_to_right: DirectionalOverlap
    right_to_left: DirectionalOverlap


class DuplicateReview(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    similarity: PairSimilarity
    verdict: PairVerdict
    prompt_sha256: str
    model: str
    completion_id: str
    prompt_tokens: int
    completion_tokens: int
    acknowledgement: str | None = None
    measurement: MeasuredOverlap | None = None


class DuplicateGroupMember(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    overlap_with_canonical: float | None


class DuplicateGroup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str
    canonical_source_id: str
    members: list[DuplicateGroupMember]
    advisory: Literal[True] = True


CONTAINMENT_COLLAPSE_THRESHOLD = 0.95
"""Share of a source's tasks its canonical parent must already hold before the source folds under it."""

DUPLICATE_GROUP_PREFIX = "overlap:"
"""Prefix of the duplicate-group ids the catalog's collapsed rows carry."""

RELATION_CANONICAL_PARENT = "canonical_parent"
"""Duplicate-group relation of the canonical parent a member folds under."""

RELATION_CROSS_SOURCE_OVERLAP = "cross_source_overlap"
"""Duplicate-group relation of a member whose tasks the canonical parent already holds."""


def duplicate_group_id(canonical_source_id: str) -> str:
    """The stable duplicate-group id for one canonical parent."""
    return DUPLICATE_GROUP_PREFIX + re.sub(r"[^a-zA-Z0-9._-]+", "-", canonical_source_id).strip("-").lower()


class SourceContainment(BaseModel):
    """One source's corpus size and the canonical source that already holds each duplicate task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    raw_task_count: int = Field(ge=0)
    duplicate_owner_counts: dict[str, int] = Field(default_factory=dict)


class CollapseRule(StrEnum):
    """Why a source folded under its parent, in the terms the collapse report prints."""

    CONTAINMENT = "containment_share>=0.95"
    CONTAINMENT_CHAIN = "containment_share>=0.95-chain"


class CollapsedSource(BaseModel):
    """A source that stops being a top-level row because its parent already holds its tasks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    parent_source_id: str
    raw_task_count: int
    duplicate_task_count: int
    containment_share: float = Field(ge=0, le=1)
    rule: CollapseRule

    @property
    def duplicate_share(self) -> float:
        """Share of the source's own tasks the duplicate map attributed to any canonical copy."""
        return self.duplicate_task_count / self.raw_task_count if self.raw_task_count else 0.0


def _dominant_owner(
    row: SourceContainment,
    rows: dict[str, SourceContainment],
) -> tuple[str, int] | None:
    """The canonical source holding most of ``row``'s duplicate tasks, by count then corpus size then id."""
    owners = {
        owner: count
        for owner, count in row.duplicate_owner_counts.items()
        if owner != row.source_id and count > 0 and owner in rows
    }
    if not owners:
        return None
    owner = min(owners, key=lambda candidate: (-owners[candidate], -rows[candidate].raw_task_count, candidate))
    return owner, owners[owner]


def collapse_contained_sources(
    containments: Sequence[SourceContainment],
    *,
    threshold: float = CONTAINMENT_COLLAPSE_THRESHOLD,
) -> tuple[CollapsedSource, ...]:
    """Collapse every source whose tasks a canonical parent already holds into that parent.

    The catalog's duplicate groups elect the largest source of an overlapping component as the
    canonical parent and fold the other members under it. This applies the same election to the
    cross-source duplicate map: a source joins its parent's group when the parent holds at least
    ``threshold`` of the source's tasks, so full subsets and near-subsets collapse by code.

    A member whose dominant parent is itself collapsed still attaches to the component's canonical
    parent, because the catalog renders one level of nesting and a group has one canonical source.

    Args:
        containments: Every source's corpus size and the canonical source behind each duplicate task.
        threshold: Share of a source's tasks the parent must hold for the source to fold.

    Returns:
        The collapsed sources in source-id order.

    Raises:
        ValueError: ``threshold`` is outside ``(0, 1]`` or a source appears twice.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"Containment threshold must be in (0, 1]: {threshold}")
    rows = {row.source_id: row for row in containments}
    if len(rows) != len(containments):
        raise ValueError("Duplicate source containment rows")

    parent_of: dict[str, str] = {}
    owner_count: dict[str, int] = {}
    for source_id, row in rows.items():
        if row.raw_task_count <= 0:
            continue
        dominant = _dominant_owner(row, rows)
        if dominant is None:
            continue
        owner, count = dominant
        if count / row.raw_task_count >= threshold:
            parent_of[source_id] = owner
            owner_count[source_id] = count

    # Connected components over the containment edges, then the largest member becomes the canonical
    # parent, choosing the lexicographically smallest id among equal corpora.
    neighbours: dict[str, set[str]] = {source_id: set() for source_id in parent_of}
    for source_id, owner in parent_of.items():
        neighbours[source_id].add(owner)
        neighbours.setdefault(owner, set()).add(source_id)
    canonical_of: dict[str, str] = {}
    seen: set[str] = set()
    for source_id in sorted(neighbours):
        if source_id in seen:
            continue
        component: list[str] = []
        stack = [source_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            stack.extend(neighbours[current] - seen)
        canonical = min(component, key=lambda member: (-rows[member].raw_task_count, member))
        for member in component:
            canonical_of[member] = canonical

    collapsed = []
    for source_id, owner in parent_of.items():
        canonical = canonical_of[source_id]
        if canonical == source_id:
            continue
        collapsed.append(
            CollapsedSource(
                source_id=source_id,
                parent_source_id=canonical,
                raw_task_count=rows[source_id].raw_task_count,
                duplicate_task_count=sum(
                    count for other, count in rows[source_id].duplicate_owner_counts.items() if other != source_id
                ),
                containment_share=min(1.0, owner_count[source_id] / rows[source_id].raw_task_count),
                rule=CollapseRule.CONTAINMENT if owner == canonical else CollapseRule.CONTAINMENT_CHAIN,
            )
        )
    return tuple(sorted(collapsed, key=lambda source: source.source_id))


class DuplicateJudgeRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    revision: str
    prompt_version: str
    prompt_sha256: str
    temperature: float = Field(ge=0.7, le=0.7, strict=True)
    top_k: int
    labelled_controls: int
    labelled_controls_passed: int
    route: Literal["hosted", "local"]
    serving_jobs: list[str]
    lease_seconds_upper_bound: float | None


class SourceIdentitySurvey(BaseModel):
    """Source identities and overlap opinions selected with one catalog snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    catalog_root: str
    snapshot_id: str
    generated_at: str
    fingerprints: dict[str, SourceFingerprint | None]
    reviews: list[DuplicateReview]
    groups: list[DuplicateGroup]
    judge: DuplicateJudgeRun | None

    @model_validator(mode="after")
    def validate_references(self) -> "SourceIdentitySurvey":
        sources = set(self.fingerprints)
        pairs = [(row.similarity.left, row.similarity.right) for row in self.reviews]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Duplicate source-pair reviews")
        for left, right in pairs:
            if left == right or left not in sources or right not in sources:
                raise ValueError("Pair reviews must reference distinct inventory sources")
        members = [member.source_id for group in self.groups for member in group.members]
        if len(set(members)) != len(members) or not set(members).issubset(sources):
            raise ValueError("Duplicate groups must partition inventory members")
        for group in self.groups:
            if group.canonical_source_id not in {member.source_id for member in group.members}:
                raise ValueError("Duplicate group canonical source must be a member")
        return self
