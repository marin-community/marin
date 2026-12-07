# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reviewed source-ingest policy; counts and artifact locations are measured later."""

import re
from enum import StrEnum
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import IntendedUse

from infra.marina.apps.rl_data_catalog.server.source_identity import SourceId

GIT_REVISION = r"^[0-9a-f]{40}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"


class IngestMode(StrEnum):
    INGEST = "ingest"
    REPAIR = "repair"
    IMPROVE = "improve"
    CONTINUE = "continue"


class ImprovementChange(StrEnum):
    """The closed allowlist of improve change classes (DESIGN.md section 2).

    Each class names its exact step list, allowed changed fields and fail-closed checks;
    anything outside this enum is refused and defaults to exclude plus repair.
    """

    ENVIRONMENT_REBUILD = "environment-rebuild"
    GRADER_REPAIR = "grader-repair"
    ROW_CONTENT_REPAIR = "row-content-repair"
    RULED_ROW_EXCLUSION = "ruled-row-exclusion"
    BINDING_RECONCILIATION = "binding-reconciliation"


class Improvement(BaseModel):
    """The typed improvement: allowlisted change classes and the pinned evidence.

    The evidence names the ruling, defect or gap record the improvement answers to; the
    config's upstream pin is the release that record answers to (the candidate release,
    or the served pin itself for ``binding-reconciliation``). Rows and counts are measured
    later and never declared here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    changes: tuple[ImprovementChange, ...] = Field(min_length=1)
    evidence: str = Field(min_length=1)
    """The pinned reference to the ruling, defect or gap record (an exact document URI)."""

    build_context_root: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The pinned object-storage root holding the change's digest-keyed build-context archives."""

    @model_validator(mode="after")
    def disjoint_changes(self) -> "Improvement":
        """Changes are unique; reconciliation runs alone; contexts pair with rebuilds."""
        if len(set(self.changes)) != len(self.changes):
            raise ValueError("improvement.changes must not repeat a change class")
        if ImprovementChange.BINDING_RECONCILIATION in self.changes and len(self.changes) > 1:
            raise ValueError("binding-reconciliation runs alone; it never combines with a version-creating class")
        if (ImprovementChange.ENVIRONMENT_REBUILD in self.changes) != (self.build_context_root is not None):
            raise ValueError(
                "improvement.build_context_root is required exactly when the changes include environment-rebuild"
            )
        return self


class IngestStage(StrEnum):
    """The sealed artifact graph's ordered stages."""

    CLAIM = "claim"
    LICENSE = "license"
    STAGE_UPSTREAM = "stage-upstream"
    CONVERT = "convert"
    DEDUP = "dedup"
    CENSUS = "census"
    FINGERPRINT_OVERLAP = "fingerprint-overlap"
    BACKEND_ORACLE = "backend-oracle"
    LEXICAL = "lexical"
    SAMPLE_QC = "sample-qc"
    DECLARE = "declare"


class CarriedOutput(BaseModel):
    """One carried stage output the lane binds beside its receipt: name to artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uri: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)


class CarriedReceipt(BaseModel):
    """One sealed parent receipt carried into a covered stage, bound by URI and sha256."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uri: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    stage_version: str | None = None
    """The stage implementation version the receipt was produced under. When set, the
    verifier refuses a receipt whose version differs from the current stage's constant —
    a stage whose semantics changed invalidates its older receipts mechanically."""
    outputs: dict[str, CarriedOutput] = Field(default_factory=dict)
    """The carried stage's outputs as the parent recorded them, keyed by the stage's output
    name. The carry verifier byte-verifies each one and re-emits it as a stage output, so a
    carried stage feeds its downstream consumers exactly what a live run would: the census-
    reentry improve carries stage-upstream, convert and dedup, and the linear graph wires
    every downstream stage from its dependency's sealed outputs."""


class CarryForward(BaseModel):
    """The typed carry-forward input: sealed receipts listed per covered stage.

    A covered stage runs as a carry-forward verifier: it binds each listed receipt by
    exact-input digest — the receipt's recorded inputs (stage, source identity, artifact
    digests) must be exactly provided by this execution — and fails closed on any
    mismatch. Usable by atlas-ingest, atlas-repair and atlas-improve alike.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipts: dict[IngestStage, tuple[CarriedReceipt, ...]] = Field(min_length=1)

    @field_validator("receipts")
    @classmethod
    def covered_stages_have_receipts(cls, value: dict[IngestStage, tuple[CarriedReceipt, ...]]):
        for stage, receipts in value.items():
            if not receipts:
                raise ValueError(f"the carry-forward input lists no receipt for covered stage {stage.value}")
        return value


class LicenseLineage(BaseModel):
    """The declared license lineage: this source's license receipt is the named
    parent's reviewed receipt, re-keyed to this source's identity (the repaired
    sub-population of the same licensed upstream; a license never changes after
    ingest). Consumed by the maintained license gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parent_source_id: SourceId = Field(min_length=1)


class AcceptanceEvidence(BaseModel):
    """A passing acceptance run that built and executed the population's contexts declaratively.

    The 2026-11-25 13:00 EST ruling makes a cohort's passing acceptance run the
    declarative execution evidence; the 2026-11-30 ruling wires that classification
    into the in-graph census. The census measures declared demands as now and
    classifies safe-with-zero-snapshots only when the execution names this run,
    whose succeeded state the submission verifies fail-closed (the census pod
    cannot resolve the cluster config to re-check).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    job: str = Field(min_length=1)
    """The acceptance Iris job name, without its /benfeuer/ prefix."""
    cluster: str = Field(min_length=1)
    """The cluster the acceptance job ran and must be verified on."""


class UpstreamPin(BaseModel):
    """An immutable HF repository revision and its source file or folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repository: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    revision: str = Field(pattern=GIT_REVISION)
    path: str = Field(min_length=1)

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value or any(c in value for c in "*?[]"):
            raise ValueError("upstream.path must name one relative file or folder without globs")
        return str(path)


class ExpectedSelection(BaseModel):
    """The served selection a workflow answers to (the declaration's dataset pin)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    dataset_revision: str = Field(pattern=GIT_REVISION)


class IngestConfig(BaseModel):
    """Policy choices for one source; supplying measured state is a schema error."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: SourceId = Field(min_length=1)
    upstream: UpstreamPin
    intended_use: tuple[IntendedUse, ...] = Field(min_length=1, max_length=1)
    converter_module: str
    cluster: str = Field(min_length=1)
    mode: IngestMode
    job_owner: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$", exclude_if=lambda value: value is None)
    landing_branch_prefix: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]+$", exclude_if=lambda value: value is None
    )
    # Excluded when absent: an optional policy block that is not part of a config's
    # content must not drift its digest, or executions sealed before the field existed
    # resume at roots that no longer compute (the multiturnchat run #9 resume).
    improvement: Improvement | None = Field(default=None, exclude_if=lambda value: value is None)
    carry_forward: CarryForward | None = Field(default=None, exclude_if=lambda value: value is None)
    license_lineage: LicenseLineage | None = Field(default=None, exclude_if=lambda value: value is None)
    acceptance_evidence: AcceptanceEvidence | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("converter_module")
    @classmethod
    def maintained_converter(cls, value: str) -> str:
        if re.fullmatch(r"(?:experiments|taskcompendium)(?:\.[A-Za-z_][A-Za-z0-9_]*)+", value) is None:
            raise ValueError("converter_module must name a maintained repository module")
        return value

    @model_validator(mode="after")
    def improvement_mode_binding(self) -> "IngestConfig":
        """The improve workflow requires a typed improvement; every other mode refuses one."""
        if self.mode is IngestMode.IMPROVE and self.improvement is None:
            raise ValueError("the improve workflow requires a typed improvement block")
        if self.mode is not IngestMode.IMPROVE and self.improvement is not None:
            raise ValueError("only the improve workflow carries an improvement block")
        if (
            self.mode is IngestMode.IMPROVE
            and self.carry_forward is not None
            and IngestStage.LICENSE in self.carry_forward.receipts
        ):
            raise ValueError(
                "the improve license gate re-measures from the registered receipt: its stage "
                "receipt cannot carry across executions (the acquisition's permitted assessment "
                "binds the current stage inputs)"
            )
        return self

    @model_validator(mode="after")
    def lineage_names_another_source(self) -> "IngestConfig":
        """A license lineage derives this source's receipt from another source's."""
        if self.license_lineage is not None and self.license_lineage.parent_source_id == self.source_id:
            raise ValueError("the license lineage's parent must name another source")
        return self

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def load_ingest_config(path: Path) -> IngestConfig:
    return IngestConfig.model_validate_json(path.read_text(encoding="utf-8"))
