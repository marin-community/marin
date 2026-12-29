# TEMPORARY SHIM (user-authorized 2026-12-22) pending #13727 rollout to Marina runtime. Delete once the runtime includes these finestore symbols.  # noqa: E501
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed catalog lifecycle rows, independent of admitted payload releases.

Vendored from ``lib/finestore/src/finestore/rl/lifecycle.py``; only the imports of the
vendored curation and status-taxonomy siblings are relative.
"""

from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from .curation import ConsumerReason, SourceUse
from .status_taxonomy import (
    DataRestriction,
    ExclusionClaim,
    PendingClaim,
    PendingStage,
    SourceMethod,
    SourceStatus,
)


class LifecycleRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    display_name: str
    status: SourceStatus
    stage: PendingStage | None = None
    owner: str | None = None
    exclusion_claims: tuple[ExclusionClaim, ...] = ()
    pending_claims: tuple[PendingClaim, ...] = ()
    consumer_findings: tuple[ConsumerReason, ...] = ()
    intended_use: SourceUse | None = None
    data_restriction: DataRestriction = DataRestriction.OPEN
    content_withheld: bool = False
    method_tags: tuple[SourceMethod, ...] = ()
    replacement_source_id: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def lifecycle_evidence(self) -> "LifecycleRow":
        if self.status is SourceStatus.PENDING and (self.stage is None or not self.owner):
            raise ValueError(f"Pending lifecycle row requires a typed stage and ownership record: {self.id}")
        if self.status is not SourceStatus.PENDING and self.stage is not None:
            raise ValueError(f"Only Pending lifecycle rows carry a Pending stage: {self.id}")
        if self.status is SourceStatus.EXCLUDED and not self.exclusion_claims:
            raise ValueError(f"Excluded lifecycle row requires typed Reasons: {self.id}")
        for claim in self.exclusion_claims:
            if not claim.evidence.is_backed:
                raise ValueError(
                    f"Exclusion claim without checkable evidence on {self.id}: "
                    f"{claim.reason.value} ({claim.evidence.kind.value})"
                )
        for claim in self.pending_claims:
            if not claim.evidence.is_backed:
                raise ValueError(
                    f"Pending claim without checkable evidence on {self.id}: "
                    f"{claim.reason.value} ({claim.evidence.kind.value})"
                )
        return self

    def storage_row(self) -> dict[str, Any]:
        record = self.model_dump(mode="json", exclude={"id", "status", "stage"})
        return {
            "id": self.id,
            "status": self.status.value,
            "stage": self.stage.value if self.stage else None,
            "record": record,
        }


class LifecycleInventory(BaseModel):
    """Immutable catalog import provenance, including source-scoped rows without pins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    load_id: str
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sources: tuple[LifecycleRow, ...]
    counts: dict[SourceStatus, StrictInt]

    @model_validator(mode="after")
    def conserved_counts(self) -> "LifecycleInventory":
        if len({row.id for row in self.sources}) != len(self.sources):
            raise ValueError("Catalog lifecycle inventory repeats a source ID")
        observed = Counter(row.status for row in self.sources)
        if self.counts != {status: observed[status] for status in SourceStatus}:
            raise ValueError("Catalog lifecycle counts differ from the immutable row inventory")
        return self
