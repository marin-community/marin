# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Domain models, enums, canonical hashing, and exceptions for Atlas v2."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID


class SourceStatus(StrEnum):
    PENDING = "Pending"
    AVAILABLE = "Available"
    EXCLUDED = "Excluded"
    DEPRECATED = "Deprecated"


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


class GraderType(StrEnum):
    RULE_BASED = "rule_based"
    UNIT_TEST = "unit_test"
    LLM_JUDGE = "llm_judge"
    NO_GRADER = "no_grader"


class BackendType(StrEnum):
    LOCAL = "local"
    SHELLBOX = "shellbox"
    DAYTONA = "daytona"


class TriageClassification(StrEnum):
    DETERMINISTIC_SOURCE_CAUSAL = "deterministic_source_causal"
    INFRA_OR_NON_SOURCE = "infra_or_non_source"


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

# Downstream stages that must be revoked whenever an upstream stage is revoked.
# Fixing a container/runtime issue in Stage 5 or Stage 6 does NOT revoke qc_review.
DOWNSTREAM_CASCADE: dict[StageName, tuple[StageName, ...]] = {
    StageName.LICENSE_CHECK: (
        StageName.ARCHIVE,
        StageName.CONVERT,
        StageName.DEDUP,
        StageName.BUILD_ENV,
        StageName.RUNTIME_CHECK,
        StageName.QC_REVIEW,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ),
    StageName.ARCHIVE: (
        StageName.CONVERT,
        StageName.DEDUP,
        StageName.BUILD_ENV,
        StageName.RUNTIME_CHECK,
        StageName.QC_REVIEW,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ),
    StageName.CONVERT: (
        StageName.DEDUP,
        StageName.BUILD_ENV,
        StageName.RUNTIME_CHECK,
        StageName.QC_REVIEW,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ),
    StageName.DEDUP: (
        StageName.BUILD_ENV,
        StageName.RUNTIME_CHECK,
        StageName.QC_REVIEW,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ),
    StageName.BUILD_ENV: (
        StageName.RUNTIME_CHECK,
        StageName.DECONTAMINATE,
        StageName.COMMIT_DB,
    ),
    StageName.RUNTIME_CHECK: (StageName.COMMIT_DB,),
    StageName.QC_REVIEW: (StageName.DECONTAMINATE, StageName.COMMIT_DB),
    StageName.DECONTAMINATE: (StageName.COMMIT_DB,),
    StageName.COMMIT_DB: (),
}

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


def expand_cascade(stages: tuple[StageName, ...] | list[StageName] | set[StageName]) -> list[StageName]:
    """Expand a set of stages with their transitive downstream cascade in pipeline order."""
    expanded: set[StageName] = set()
    for stage in stages:
        expanded.add(stage)
        expanded.update(DOWNSTREAM_CASCADE[stage])
    return [s for s in PER_SOURCE_STAGES if s in expanded]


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
    """Raised when attempting to insert a second valid receipt for the same (source_id, stage)."""


class CompatProbeFailedError(AtlasError):
    """Raised when Release Stage 2 fails API, asset, or Playwright checks."""


class PostFlipSmokeFailedError(AtlasError):
    """Raised when Release Stage 3 post-flip Playwright smoke fails and triggers rollback."""


# ---------------------------------------------------------------------------
# Desired-State Source Specs (Git-versioned)
# ---------------------------------------------------------------------------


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
    declared_startup_timeout: float = 60.0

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


@dataclass(frozen=True)
class RLSource:
    source_id: str
    upstream: UpstreamPin
    converter: ConverterSpec
    grader: GraderSpec
    spec_commit_sha: str
    intended_use: str = "rl"
    env_spec: EnvSpec | None = None
    modes: StageModes = field(default_factory=StageModes)

    def component_digests(self) -> "RegistryDigests":
        upstream_digest = sha256_json(self.upstream.to_dict())
        converter_digest = self.converter.digest()
        env_digest = self.env_spec.digest() if self.env_spec is not None else None
        grader_digest = self.grader.digest()
        modes_digest = self.modes.digest()
        spec_digest = sha256_json(
            {
                "source_id": self.source_id,
                "intended_use": self.intended_use,
                "upstream_digest": upstream_digest,
                "converter_digest": converter_digest,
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
# TaskSpec (Canonical Converted Row)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    prompt: str
    grader_type: GraderType
    grader_config: dict[str, Any] = field(default_factory=dict)
    reference_solution: str | None = None
    dockerfile: str | None = None
    declared_startup_timeout: float | None = None
    intended_use: str = "rl"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def env_digest(self) -> str | None:
        if not self.dockerfile:
            return None
        return sha256_bytes(self.dockerfile.encode("utf-8"))

    def to_row(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "grader_type": self.grader_type.value,
            "grader_config_json": json.dumps(self.grader_config, sort_keys=True),
            "reference_solution": self.reference_solution,
            "dockerfile": self.dockerfile,
            "env_digest": self.env_digest,
            "declared_startup_timeout": self.declared_startup_timeout,
            "intended_use": self.intended_use,
            "metadata_json": json.dumps(self.metadata, sort_keys=True),
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=str(row["task_id"]),
            prompt=str(row["prompt"]),
            grader_type=GraderType(row["grader_type"]),
            grader_config=json.loads(row.get("grader_config_json") or "{}"),
            reference_solution=row.get("reference_solution"),
            dockerfile=row.get("dockerfile"),
            declared_startup_timeout=(
                float(row["declared_startup_timeout"]) if row.get("declared_startup_timeout") is not None else None
            ),
            intended_use=str(row.get("intended_use") or "rl"),
            metadata=json.loads(row.get("metadata_json") or "{}"),
        )


# ---------------------------------------------------------------------------
# Postgres State Records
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
class RegistryRow:
    source_id: str
    status: SourceStatus
    exclusion_reason: str | None = None
    replacement_source_id: str | None = None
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
    app_sha: str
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
class GroupedActionItem:
    signature: str
    diagnosis: str
    affected_sources: list[str]
    total_affected_tasks: int
    evidence_uris: list[str]


@dataclass(frozen=True)
class PendingInfraBlock:
    source_id: str
    action_items: list[InfraActionItem]
    evidence_uri: str


@dataclass(frozen=True)
class AtlasCurrent:
    load_id: str
    previous_load_id: str | None
    app_sha: str
    marina_revision: str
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
    created_at: datetime


@dataclass(frozen=True)
class LoadSourceRecord:
    load_id: str
    source_id: str
    status: SourceStatus
    final_tasks_uri: str | None
    final_tasks_sha256: str | None
    final_task_count: int | None
    commit_receipt_id: UUID | None
    receipts: dict[str, str]
