# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed progress receipts and the portable preflight input contract."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel


class BrowserScope(StrEnum):
    REPRESENTATIVE = "representative"
    FULL = "full"


@dataclass(frozen=True)
class ReleaseInputs:
    source_counts_sha256: str
    source_counts_json: str
    oracle_inventory_sha256: str | None = None


@dataclass(frozen=True)
class CommandResult:
    gate: str
    command: list[str]
    exit_code: int
    log: str


@dataclass(frozen=True)
class ReleaseTarget:
    id: str
    origin: str
    service_url: str


@dataclass(frozen=True)
class ReleaseFailure:
    gate: str
    exception_type: str
    message: str


@dataclass(frozen=True)
class CatalogLoadSelection:
    load_id: str
    snapshot_id: str


@dataclass(frozen=True)
class CurriculumLoadSelection:
    name: str
    load_id: str | None
    previous_load_id: str | None


@dataclass(frozen=True)
class IdentityLoadSelection:
    load_id: str
    measurement_id: str


@dataclass(frozen=True)
class CatalogSelections:
    selected: CatalogLoadSelection
    curriculum: list[CurriculumLoadSelection]
    identity_selection: list[IdentityLoadSelection]


@dataclass
class ReleaseReceipt:
    phase: Literal["preflight", "hosted", "postpublish"]
    revision: int | None
    started_at: str
    target: ReleaseTarget
    production_id: str
    version: int = 2
    blocking: bool = True
    passed: bool = False
    gate: str = "arguments"
    source_revision: str | None = None
    finished_at: str | None = None
    inputs: ReleaseInputs | None = None
    production_version: int | None = None
    preview_base_version: int | None = None
    commands: list[CommandResult] = field(default_factory=list)
    package: dict[str, Any] | None = None
    sealed_loads: bool = False
    evidence_before: CatalogSelections | None = None
    evidence_after: CatalogSelections | None = None
    expected_sources: dict[str, Any] | None = None
    browser: dict[str, Any] | None = None
    api_invariants: dict[str, Any] | None = None
    code_gates_from: str | None = None
    """The passing preflight checkout that covers this check's code gates, when they were not rerun."""
    error: ReleaseFailure | None = None


class PreflightBaseline(BaseModel):
    """Required preflight fields for a later immutable hosted-revision check."""

    version: Literal[2]
    phase: Literal["preflight"]
    passed: Literal[True]
    source_revision: str
    inputs: ReleaseInputs
    production_version: int
    preview_base_version: int
    package: dict[str, Any]
    evidence_before: CatalogSelections
    expected_sources: dict[str, Any]
    browser: dict[str, Any]
    api_invariants: dict[str, Any]
