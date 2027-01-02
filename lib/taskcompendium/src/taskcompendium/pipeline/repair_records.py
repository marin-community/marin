# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared records for targeted repairs to pinned task rows."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from taskcompendium.models import Source

SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class RepairFinding(BaseModel):
    """The detected reason and the exact input a repair is allowed to replace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repair_id: str
    repair_version: str
    defect: str
    source: Source
    input_sha256: SHA256


class RepairStatus(StrEnum):
    VERIFIED = "verified"
    STALE_INPUT = "stale_input"
    UNSUPPORTED = "unsupported"
    SOURCE_DEFECT = "source_defect"
    CONTROLS_FAILED = "controls_failed"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


class RepairReceipt(BaseModel):
    """Audit metadata only; candidates and private control contents belong in separate artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    finding: RepairFinding
    status: RepairStatus
    reason: str
    output_sha256: SHA256 | None = None
    evidence_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def output_requires_verification(self) -> "RepairReceipt":
        if (self.output_sha256 is not None) != (self.status == RepairStatus.VERIFIED):
            raise ValueError("exactly the verified repairs must have an output digest")
        return self
