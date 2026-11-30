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


class IngestMode(StrEnum):
    INGEST = "ingest"
    REPAIR = "repair"
    REQUALIFY = "requalify"


class RequalifyDefect(StrEnum):
    """The typed defect a requalification re-drives evidence for.

    ``CHANGED_BYTES_CONTROLS``: an admitted or pending source's pinned release carries
    changed-bytes rows whose outcomes verify only through fresh oracle/noop control
    pairs (the repaired-pin verifier ruling), so the admission evidence must be
    re-driven through the graph's own backend/oracle controls.
    """

    CHANGED_BYTES_CONTROLS = "changed-bytes-controls"


class Requalification(BaseModel):
    """The typed defect and its pinned evidence for one requalification.

    The defect names what must be re-proven; the evidence pins the ruling or defect
    record the requalification answers to. Configs without a requalification block
    cannot enter the requalify workflow, and the requalify workflow refuses configs
    without one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    defect: RequalifyDefect
    evidence: str = Field(min_length=1)
    """The pinned reference to the ruling or defect record (an exact document URI)."""

    build_context_root: str = Field(min_length=1)
    """The pinned object-storage root holding the defect's digest-keyed build context archives."""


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


class IngestConfig(BaseModel):
    """Policy choices for one source; supplying measured state is a schema error."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: SourceId = Field(min_length=1)
    upstream: UpstreamPin
    intended_use: tuple[IntendedUse, ...] = Field(min_length=1, max_length=1)
    converter_module: str
    cluster: str = Field(min_length=1)
    mode: IngestMode
    # Excluded when absent: an optional policy block that is not part of a config's
    # content must not drift its digest, or executions sealed before the field existed
    # resume at roots that no longer compute (the multiturnchat run #9 resume).
    requalification: Requalification | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("converter_module")
    @classmethod
    def maintained_converter(cls, value: str) -> str:
        if re.fullmatch(r"(?:experiments|taskcompendium)(?:\.[A-Za-z_][A-Za-z0-9_]*)+", value) is None:
            raise ValueError("converter_module must name a maintained repository module")
        return value

    @model_validator(mode="after")
    def requalification_mode_binding(self) -> "IngestConfig":
        """The requalify workflow requires a typed requalification; every other mode refuses one."""
        if self.mode is IngestMode.REQUALIFY and self.requalification is None:
            raise ValueError("the requalify workflow requires a typed requalification block")
        if self.mode is not IngestMode.REQUALIFY and self.requalification is not None:
            raise ValueError("only the requalify workflow carries a requalification block")
        return self

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def load_ingest_config(path: Path) -> IngestConfig:
    return IngestConfig.model_validate_json(path.read_text(encoding="utf-8"))
