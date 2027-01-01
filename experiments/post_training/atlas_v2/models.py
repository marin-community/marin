# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Domain models, enums, canonical hashing, and exceptions for Atlas v2."""

import hashlib
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, TypeVar
from uuid import UUID

from finestore.rl.curation import SourceUse
from finestore.rl.status_taxonomy import DriftComponent, SourceStatus

_T = TypeVar("_T")
TASKCOMPENDIUM_SPEC_KEY = "taskcompendium_spec"
ATLAS_TASK_ROW_VERSION = "task-json-v2"
OVERLAP_GROUP_PREFIX = "overlap:"


class StageName(StrEnum):
    LICENSE_CHECK = "license_check"
    ARCHIVE = "archive"
    CONVERT = "convert"
    DEDUP = "dedup"
    BUILD_ENV = "build_env"
    RUNTIME_CHECK = "runtime_check"
    QC_REVIEW = "qc_review"
    DECONTAMINATE = "decontaminate"
    COMMIT_DB = "commit_db"


class ReleaseStageName(StrEnum):
    SNAPSHOT_DB = "snapshot_db"
    COMPAT_PROBE = "compat_probe"
    FLIP_LIVE = "flip_live"


class ReceiptStatus(StrEnum):
    VALID = "valid"
    REVOKED = "revoked"


class ExecutionMode(StrEnum):
    PERMISSIVE = "permissive"
    STRICT = "strict"


class QcTier(StrEnum):
    SAMPLE = "SAMPLE"
    FULL = "FULL"


class RunVerb(StrEnum):
    INGEST = "ingest"
    REPAIR = "repair"
    IMPROVE = "improve"


class UpstreamHost(StrEnum):
    HF = "hf"
    GITHUB = "github"
    LOCAL = "local"
    URL = "url"


class SourceFormat(StrEnum):
    JSONL = "jsonl"
    PARQUET = "parquet"
    HARBOR = "harbor"
    CSV = "csv"
    XML = "xml"
    GENERATED = "generated"


class SourceType(StrEnum):
    RLVR = "RLVR"
    SFT = "SFT"
    EVAL = "EVAL"
    RLHF = "RLHF"


class SourceType(StrEnum):
    RLVR = "RLVR"
    SFT = "SFT"
    EVAL = "EVAL"
    RLHF = "RLHF"


class GraderType(StrEnum):
    RULE_BASED = "rule_based"
    UNIT_TEST = "unit_test"
    LLM_JUDGE = "llm_judge"
    NO_GRADER = "no_grader"


class BackendType(StrEnum):
    LOCAL = "local"
    SHELLBOX = "shellbox"
    DAYTONA = "daytona"


class ControlMode(StrEnum):
    NOOP_ONLY = "noop_only"
    NOOP_AND_ORACLE = "noop_and_oracle"


class TriageClassification(StrEnum):
    DETERMINISTIC_SOURCE_CAUSAL = "deterministic_source_causal"
    INFRA_OR_NON_SOURCE = "infra_or_non_source"


DEFAULT_STARTUP_TIMEOUT = 60.0
DEFAULT_HEARTBEAT_INTERVAL = 60.0
DEFAULT_LEASE_TTL = 300

BLOCKED_DISPOSITIONS: frozenset[str] = frozenset({"ban", "unresolved", "failed"})

PER_SOURCE_STAGES: tuple[StageName, ...] = (
    StageName.LICENSE_CHECK,
    StageName.ARCHIVE,
    StageName.CONVERT,
    StageName.DEDUP,
    StageName.BUILD_ENV,
    StageName.RUNTIME_CHECK,
    StageName.QC_REVIEW,
    StageName.DECONTAMINATE,
    StageName.COMMIT_DB,
)

REQUIRED_COMMIT_STAGES: tuple[StageName, ...] = PER_SOURCE_STAGES[:-1]

DOWNSTREAM_CASCADE: Mapping[StageName, tuple[StageName, ...]] = MappingProxyType(
    {stage: PER_SOURCE_STAGES[index + 1 :] for index, stage in enumerate(PER_SOURCE_STAGES)}
)

PLAYWRIGHT_ROUTES: tuple[str, ...] = (
    "/",
    "/status.html",
    "/difficulty.html",
    "/curriculum.html",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(encoded)


def slug(source_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", source_id).strip("-").lower()


def seeded_sample(items: Sequence[_T], n: int, seed: int = 0) -> list[_T]:
    """Draw up to n items uniformly without replacement while preserving input order."""
    if len(items) <= n:
        return list(items)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in indices]


def expand_cascade(stages: Sequence[StageName] | set[StageName]) -> list[StageName]:
    """Expand a set of stages with their transitive downstream cascade in pipeline order."""
    expanded: set[StageName] = set()
    for stage in stages:
        expanded.add(stage)
        expanded.update(DOWNSTREAM_CASCADE[stage])
    return [s for s in PER_SOURCE_STAGES if s in expanded]


def is_blocked_receipt(receipt: "StageReceipt") -> bool:
    return str(receipt.output_ref.get("disposition") or "") in BLOCKED_DISPOSITIONS


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------


class AtlasError(Exception):
    """Base error for Atlas v2."""


class LockHeldError(AtlasError):
    """Raised when another active lease holds a source or release lock."""


class PrerequisiteMissingError(AtlasError):
    """Raised when a required upstream valid receipt is absent or non-passing."""


class PromotionBlockedError(AtlasError):
    """Raised when Stage 9 promotion checks fail (e.g. commit not on origin/main)."""


class IntegrityError(AtlasError):
    """Raised on digest mismatch or immutable write conflict."""


class DuplicateValidReceiptError(AtlasError):
    """Raised when attempting to insert a second valid receipt for the same key."""


class CompatProbeFailedError(AtlasError):
    """Raised when Release Stage 2 fails API, asset, or Playwright checks."""


class PostFlipSmokeFailedError(AtlasError):
    """Raised when Release Stage 3 post-flip Playwright smoke fails and triggers rollback."""


# ---------------------------------------------------------------------------
# Desired-State Source Specs & Run Context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunContext:
    """Shared execution metadata threaded through pipeline stages."""

    run_id: UUID
    stage_commit_sha: str
    main_commit_sha: str
    storage_root: str
    iris_job_id: str | None = None
    on_main: bool = True


@dataclass(frozen=True)
class UpstreamPin:
    host: UpstreamHost
    repo: str
    revision: str
    subpath: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host.value,
            "repo": self.repo,
            "revision": self.revision,
            "subpath": self.subpath,
        }


@dataclass(frozen=True)
class ConverterSpec:
    name: str
    source_format: SourceFormat
    version: str
    config: dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        return sha256_json(
            {
                "name": self.name,
                "source_format": self.source_format.value,
                "version": self.version,
                "config": self.config,
            }
        )


@dataclass(frozen=True)
class EnvSpec:
    name: str
    version: str
    dockerfile: str | None = None
    declared_startup_timeout: float = DEFAULT_STARTUP_TIMEOUT

    def digest(self) -> str:
        return sha256_json(
            {
                "name": self.name,
                "version": self.version,
                "dockerfile": self.dockerfile,
                "declared_startup_timeout": self.declared_startup_timeout,
            }
        )


@dataclass(frozen=True)
class GraderSpec:
    name: str
    grader_type: GraderType
    version: str
    shared: bool = True
    config: dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        return sha256_json(
            {
                "name": self.name,
                "grader_type": self.grader_type.value,
                "version": self.version,
                "shared": self.shared,
                "config": self.config,
            }
        )


@dataclass(frozen=True)
class StageModes:
    build_mode: ExecutionMode = ExecutionMode.PERMISSIVE
    runtime_mode: ExecutionMode = ExecutionMode.PERMISSIVE
    qc_tier: QcTier = QcTier.SAMPLE
    qc_mode: ExecutionMode = ExecutionMode.PERMISSIVE
    decontam_mode: ExecutionMode = ExecutionMode.PERMISSIVE

    def to_dict(self) -> dict[str, str]:
        return {
            "build_mode": self.build_mode.value,
            "runtime_mode": self.runtime_mode.value,
            "qc_tier": self.qc_tier.value,
            "qc_mode": self.qc_mode.value,
            "decontam_mode": self.decontam_mode.value,
        }

    def digest(self) -> str:
        return sha256_json(self.to_dict())


ATLAS_V2_TAG = "atlas-v2"
"""The provenance tag Atlas v2 derives for every source it publishes."""

DECLARED_USE_VALUES: frozenset[str] = frozenset({SourceUse.TRAIN.value, SourceUse.EVAL.value})
"""The uses a catalog declaration can state; a source has no other use."""

PUBLISHING_STATUSES: frozenset[SourceStatus] = frozenset({SourceStatus.AVAILABLE})
"""The statuses whose rows publish curated tasks, and so must state their declaration."""


def served_tags(declared_tags: Sequence[str]) -> list[str]:
    """Every tag Atlas serves for a source: its declared tags plus the derived provenance tag."""
    return sorted({*(tag for tag in declared_tags if tag), ATLAS_V2_TAG})


@dataclass(frozen=True)
class RLSource:
    """One ingest spec bound to the declaration facts its catalog entry states.

    ``intended_use`` and ``declared_tags`` travel from the source declaration
    (``all_sources()``). Neither carries a fallback: an Atlas v2 release never
    invents a use the catalog did not declare.
    """

    source_id: str
    upstream: UpstreamPin
    converter: ConverterSpec
    grader: GraderSpec
    spec_commit_sha: str
    intended_use: str
    declared_tags: tuple[str, ...]
    env_spec: EnvSpec | None = None
    modes: StageModes = field(default_factory=StageModes)
    license_sha256: str | None = None
    source_type: SourceType | None = None

    def resolve_source_type(self) -> SourceType:
        """Validate and return this source's canonical Atlas type (RLVR, SFT, EVAL, or RLHF)."""
        if self.source_type is not None:
            if not isinstance(self.source_type, SourceType):
                raise ValueError(f"{self.source_id}: invalid source_type {self.source_type!r}")
            return self.source_type
        use = self.intended_use.strip().lower()
        if use == "eval":
            return SourceType.EVAL
        if use == "sft":
            return SourceType.SFT
        if use in {"rlhf", "alignment"}:
            return SourceType.RLHF
        if use in {"rl", "train", "rlvr"}:
            return SourceType.RLVR
        raise ValueError(
            f"{self.source_id}: cannot resolve canonical SourceType (RLVR|SFT|EVAL|RLHF) "
            f"from intended_use={self.intended_use!r}"
        )

    def __post_init__(self) -> None:
        if self.intended_use not in DECLARED_USE_VALUES:
            raise ValueError(
                f"{self.source_id}: intended_use must be one of {sorted(DECLARED_USE_VALUES)}, "
                f"got {self.intended_use!r}"
            )
        if [tag for tag in self.declared_tags if not isinstance(tag, str) or not tag]:
            raise ValueError(f"{self.source_id}: declared_tags must be the declaration's tag strings")

    @property
    def tags(self) -> list[str]:
        """The tags Atlas serves for this source: its declared tags plus the derived provenance tag."""
        return served_tags(self.declared_tags)

    @property
    def is_benchmark(self) -> bool:
        return "benchmark" in self.declared_tags

    def component_digests(self) -> "RegistryDigests":
        """Return the component digests this declaration stamps on a registry row.

        The composite ``spec_digest`` covers only the drift baseline, so a converter change leaves it
        unchanged: Atlas serves the archived converted tasks of an already-converted source, and the
        converter declared on main cannot invalidate them. ``converter_digest`` is still returned.
        """
        upstream = self.upstream.to_dict()
        if self.license_sha256 is not None:
            upstream["license_sha256"] = self.license_sha256
        upstream_digest = sha256_json(upstream)
        converter_digest = self.converter.digest()
        env_digest = self.env_spec.digest() if self.env_spec is not None else None
        grader_digest = self.grader.digest()
        modes_digest = self.modes.digest()
        spec_digest = sha256_json(
            {
                "source_id": self.source_id,
                "intended_use": self.intended_use,
                # The canonical type is part of the spec identity: an override that changes what
                # the source means must invalidate the commit receipt, not ride the fast path.
                "source_type": self.resolve_source_type().value,
                "upstream_digest": upstream_digest,
                "env_digest": env_digest,
                "grader_digest": grader_digest,
                "modes_digest": modes_digest,
                "modes": self.modes.to_dict(),
            }
        )
        return RegistryDigests(
            spec_digest=spec_digest,
            upstream_digest=upstream_digest,
            converter_digest=converter_digest,
            env_digest=env_digest,
            grader_digest=grader_digest,
            modes_digest=modes_digest,
            modes=self.modes.to_dict(),
        )


# ---------------------------------------------------------------------------
# Task Row & Fingerprint Projections
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """Lightweight Atlas v2 task-row projection for Parquet persistence and stage validation."""

    task_id: str
    prompt: str
    grader_type: GraderType
    grader_config: dict[str, Any] = field(default_factory=dict)
    reference_solution: str | None = None
    dockerfile: str | None = None
    declared_startup_timeout: float | None = None
    declared_turn_timeout: float | None = None
    intended_use: str = "rl"
    metadata: dict[str, Any] = field(default_factory=dict)
    has_golden_control: bool = False

    @property
    def env_digest(self) -> str | None:
        if not self.dockerfile:
            return None
        return sha256_bytes(self.dockerfile.encode("utf-8"))

    def to_row(self) -> dict[str, Any]:
        grader_config = dict(self.grader_config)
        task_spec = grader_config.pop(TASKCOMPENDIUM_SPEC_KEY, None)
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "grader_type": self.grader_type.value,
            "task_json": json.dumps(task_spec, sort_keys=True) if task_spec is not None else None,
            "grader_config_json": json.dumps(grader_config, sort_keys=True),
            "reference_solution": self.reference_solution,
            "dockerfile": self.dockerfile,
            "env_digest": self.env_digest,
            "declared_startup_timeout": self.declared_startup_timeout,
            "declared_turn_timeout": self.declared_turn_timeout,
            "intended_use": self.intended_use,
            "metadata_json": json.dumps(self.metadata, sort_keys=True),
            "has_golden_control": self.has_golden_control,
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "TaskSpec":
        grader_config = json.loads(row.get("grader_config_json") or "{}")
        if task_json := row.get("task_json"):
            grader_config[TASKCOMPENDIUM_SPEC_KEY] = json.loads(task_json)
        return cls(
            task_id=str(row["task_id"]),
            prompt=str(row["prompt"]),
            grader_type=GraderType(row["grader_type"]),
            grader_config=grader_config,
            reference_solution=row.get("reference_solution"),
            dockerfile=row.get("dockerfile"),
            declared_startup_timeout=(
                float(row["declared_startup_timeout"]) if row.get("declared_startup_timeout") is not None else None
            ),
            declared_turn_timeout=(
                float(row["declared_turn_timeout"]) if row.get("declared_turn_timeout") is not None else None
            ),
            intended_use=str(row.get("intended_use") or "rl"),
            metadata=json.loads(row.get("metadata_json") or "{}"),
            has_golden_control=bool(row.get("has_golden_control", False)),
        )


@dataclass(frozen=True)
class TaskFingerprint:
    task_id: str
    normalized_prompt_sha256: str
    minhash: list[int]

    def to_row(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "normalized_prompt_sha256": self.normalized_prompt_sha256,
            "minhash": self.minhash,
        }


# ---------------------------------------------------------------------------
# Database State Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegistryDigests:
    spec_digest: str
    upstream_digest: str
    converter_digest: str
    env_digest: str | None
    grader_digest: str
    modes_digest: str
    modes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SourceDrift:
    """Why a served source left Available, and the stage its re-run resumes from.

    ``entry_stage`` is the earliest invalidated stage and only ever moves
    earlier while the source stays drifted. ``old_digests`` is the declaration
    the last committed task release was produced from; ``new_digests`` is the
    declaration that invalidated it.
    """

    entry_stage: StageName
    changed_components: tuple[DriftComponent, ...]
    old_digests: RegistryDigests | None
    new_digests: RegistryDigests | None
    spec_commit_sha: str
    detected_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_stage": self.entry_stage.value,
            "changed_components": [component.value for component in self.changed_components],
            "old_digests": self.old_digests.to_dict() if self.old_digests is not None else None,
            "new_digests": self.new_digests.to_dict() if self.new_digests is not None else None,
            "spec_commit_sha": self.spec_commit_sha,
            "detected_at": self.detected_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SourceDrift":
        detected_at = payload["detected_at"]
        return cls(
            entry_stage=StageName(payload["entry_stage"]),
            changed_components=tuple(
                DriftComponent(str(component)) for component in payload.get("changed_components") or ()
            ),
            old_digests=_digests_from(payload.get("old_digests")),
            new_digests=_digests_from(payload.get("new_digests")),
            spec_commit_sha=str(payload.get("spec_commit_sha") or ""),
            detected_at=detected_at if isinstance(detected_at, datetime) else datetime.fromisoformat(str(detected_at)),
        )

    def merged_with(self, later: "SourceDrift") -> "SourceDrift":
        """Fold a later detection into this record, never moving the entry stage later."""
        entry_stage = (
            later.entry_stage
            if PER_SOURCE_STAGES.index(later.entry_stage) < PER_SOURCE_STAGES.index(self.entry_stage)
            else self.entry_stage
        )
        return SourceDrift(
            entry_stage=entry_stage,
            changed_components=tuple(
                sorted(set(self.changed_components) | set(later.changed_components), key=lambda c: c.value)
            ),
            old_digests=self.old_digests or later.old_digests,
            new_digests=later.new_digests,
            spec_commit_sha=later.spec_commit_sha,
            detected_at=later.detected_at,
        )


def _digests_from(payload: Mapping[str, Any] | None) -> "RegistryDigests | None":
    if not payload:
        return None
    return RegistryDigests(**payload)


@dataclass(frozen=True)
class RegistryRow:
    source_id: str
    status: SourceStatus
    exclusion_reason: str | None = None
    replacement_source_id: str | None = None
    parent_source_id: str | None = None
    spec_digest: str | None = None
    upstream_digest: str | None = None
    converter_digest: str | None = None
    env_digest: str | None = None
    grader_digest: str | None = None
    modes_digest: str | None = None
    modes: dict[str, str] = field(default_factory=dict)
    spec_commit_sha: str | None = None
    on_main: bool = False
    upstream: dict[str, Any] | None = None
    final_tasks_uri: str | None = None
    final_tasks_sha256: str | None = None
    final_task_count: int | None = None
    commit_receipt_id: UUID | None = None
    source_drift: SourceDrift | None = None


CANONICAL_QC_RESULTS: frozenset[str] = frozenset({"GOOD", "SOME_ISSUES", "BAD"})

_QC_VERDICT_TO_RESULT: dict[str, str] = {
    "good": "GOOD",
    "some issues": "SOME_ISSUES",
    "some_issues": "SOME_ISSUES",
    "bad": "BAD",
}


def normalize_qc_result(raw: str | None) -> str:
    """Normalize a QC verdict string to GOOD | SOME_ISSUES | BAD; reject 'Not assessed' or blank."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid QC verdict {raw!r}; expected one of {sorted(CANONICAL_QC_RESULTS)}")
    normalized = _QC_VERDICT_TO_RESULT.get(raw.strip().lower())
    if normalized is None:
        raise ValueError(f"Invalid QC verdict {raw!r}; expected one of {sorted(CANONICAL_QC_RESULTS)}")
    return normalized


@dataclass(frozen=True)
class SnapshotSourceInput:
    source_id: str
    status: str
    exclusion_reason: str | None
    replacement_source_id: str | None
    final_tasks_uri: str | None
    final_tasks_sha256: str | None
    final_task_count: int | None
    commit_receipt_id: str | None
    pinned_receipts: dict[str, str]
    duplicate_group_id: str | None = None
    parent_source_id: str | None = None
    overlap_fraction: float | None = None
    relation: str | None = None
    grader_type: str | None = None
    shared_vs_separate_grader: str | None = None
    grading_environment: dict[str, Any] | None = None
    qc_result: str | None = None
    qc_issue_rate: float | None = None
    qc_panel_uri: str | None = None
    qc_panel_sha256: str | None = None
    source_drift: dict[str, Any] | None = None
    intended_use: str | None = None
    declared_tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DeclarationMissingError(ValueError):
    """A source reached a release step without the declaration facts its catalog entry states."""


def require_declaration(
    *,
    source_id: str,
    status: SourceStatus,
    intended_use: str | None,
    declared_tags: Sequence[str],
) -> tuple[str | None, list[str]]:
    """Return one source's declared use and served tags, refusing a published source without them.

    Only a publishing status (``Available``) releases curated tasks, so only that
    status must state the declaration the row came from. Any other status may
    still be un-declared inventory, and its projection reports it as such.
    """
    if status not in PUBLISHING_STATUSES:
        return intended_use, served_tags(declared_tags)
    if intended_use is None or intended_use not in DECLARED_USE_VALUES:
        raise DeclarationMissingError(
            f"{source_id}: {status.value} source declares no intended use; "
            "a missing declaration never defaults to train"
        )
    return intended_use, served_tags(declared_tags)


@dataclass(frozen=True)
class SourceLock:
    source_id: str
    stage: StageName
    run_id: UUID
    iris_job_id: str | None
    acquired_at: datetime
    lease_expires_at: datetime


@dataclass(frozen=True)
class ReleaseLock:
    lock_key: str
    stage: ReleaseStageName
    run_id: UUID
    iris_job_id: str | None
    acquired_at: datetime
    lease_expires_at: datetime


@dataclass(frozen=True)
class StageReceipt:
    receipt_id: UUID
    source_id: str
    stage: StageName
    status: ReceiptStatus
    stage_commit_sha: str
    input_pin: dict[str, Any]
    output_ref: dict[str, Any]
    created_at: datetime
    revoked_by_stage: str | None = None
    revoked_at: datetime | None = None
    revoked_reason: str | None = None


@dataclass(frozen=True)
class ReleaseReceipt:
    receipt_id: UUID
    load_id: str
    stage: ReleaseStageName
    status: ReceiptStatus
    stage_commit_sha: str
    input_pin: dict[str, Any]
    output_ref: dict[str, Any]
    created_at: datetime
    revoked_by_stage: str | None = None
    revoked_at: datetime | None = None
    revoked_reason: str | None = None


@dataclass(frozen=True)
class RevocationEvent:
    source_id: str
    revoked_stages: list[StageName]
    reasons: list[str]
    demoted_from_available: bool = False
    entry_stage: StageName | None = None


@dataclass(frozen=True)
class DeprecationEvent:
    event_id: UUID
    source_id: str
    previous_status: SourceStatus
    replacement_source_id: str | None
    reason: str
    created_at: datetime


@dataclass(frozen=True)
class InfraActionItem:
    signature: str
    diagnosis: str
    affected_task_count: int
    source_id: str = ""
    stage: str = StageName.RUNTIME_CHECK.value
    evidence_uri: str = ""
    evidence_sha256: str = ""


@dataclass(frozen=True)
class SnapshotInputs:
    sources: tuple[SnapshotSourceInput, ...]
    open_action_items: tuple[InfraActionItem, ...]


@dataclass(frozen=True)
class GroupedActionItem:
    signature: str
    diagnosis: str
    affected_sources: list[str]
    total_affected_tasks: int
    evidence_uris: list[str]


@dataclass(frozen=True)
class SourceInfraBlock:
    source_id: str
    action_items: list[InfraActionItem]
    evidence_uri: str


@dataclass(frozen=True)
class AtlasCurrent:
    load_id: str
    previous_load_id: str | None
    flipped_by_run_id: UUID
    updated_at: datetime


@dataclass(frozen=True)
class DuplicateGroupMember:
    group_id: str
    source_id: str
    parent_source_id: str | None
    overlap_fraction: float
    relation: str  # "env_condense_fork" | "cross_source_overlap" | "canonical_parent"


@dataclass(frozen=True)
class LoadMetadata:
    load_id: str
    main_commit_sha: str
    run_id: UUID
    available_sources: int
    pending_sources: int
    excluded_sources: int
    deprecated_sources: int
    total_tasks: int
    open_action_items: list[InfraActionItem]
    created_at: datetime
    drifted_sources: int = 0


@dataclass(frozen=True)
class LoadSourceRecord:
    load_id: str
    source_id: str
    status: SourceStatus
    exclusion_reason: str | None
    replacement_source_id: str | None
    duplicate_group_id: str | None
    parent_source_id: str | None
    overlap_fraction: float | None
    relation: str | None
    final_tasks_uri: str | None
    final_tasks_sha256: str | None
    final_task_count: int | None
    commit_receipt_id: UUID | None
    receipts: dict[str, str]
    grader_type: str | None = None
    shared_vs_separate_grader: str | None = None
    grading_environment: dict[str, Any] | None = None
    qc_result: str | None = None
    qc_issue_rate: float | None = None
    qc_panel_uri: str | None = None
    qc_panel_sha256: str | None = None
    source_drift: SourceDrift | None = None
    intended_use: str | None = None
    declared_tags: tuple[str, ...] = ()
