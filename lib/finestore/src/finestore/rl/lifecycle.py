# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed catalog lifecycle rows, independent of admitted payload releases."""

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from finestore.rl.curation import ConsumerReason, SourceUse
from finestore.rl.status_taxonomy import (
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
        return self

    def storage_row(self) -> dict[str, Any]:
        record = self.model_dump(mode="json", exclude={"id", "status", "stage"})
        return {
            "id": self.id,
            "status": self.status.value,
            "stage": self.stage.value if self.stage else None,
            "record": record,
        }
