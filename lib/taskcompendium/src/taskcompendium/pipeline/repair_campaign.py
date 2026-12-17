# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select and chain verified repairs for one source from a campaign configuration."""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from taskcompendium.models import Source
from taskcompendium.pipeline.repair_records import SHA256, RepairFinding, RepairReceipt, RepairStatus

Row = TypeVar("Row")


class SourceRepairPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_sha256: SHA256
    row_kind: str
    repairs: tuple[str, ...] = Field(min_length=1)
    mode: Literal["detect", "repair"] = "detect"

    @model_validator(mode="after")
    def unique_repairs(self) -> "SourceRepairPlan":
        if len(set(self.repairs)) != len(self.repairs):
            raise ValueError("A source plan cannot repeat a repair ID")
        return self


class RepairCampaign(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: dict[str, SourceRepairPlan] = Field(min_length=1)


@dataclass(frozen=True)
class RepairIdentity:
    """Identity of the current row in the source adapter's digest domain."""

    source: Source
    sha256: str


@dataclass(frozen=True)
class RepairStepResult[Row]:
    receipt: RepairReceipt
    replacement: Row | None = None


@dataclass(frozen=True)
class DetectedRepair[Row]:
    """A pinned finding and its deferred application and verification."""

    finding: RepairFinding
    verify: Callable[[], Awaitable[RepairStepResult[Row]]]


@dataclass(frozen=True)
class RepairStage[Row]:
    row_kind: str
    version: str
    detect: Callable[[Row], Awaitable[DetectedRepair[Row] | None]]


@dataclass(frozen=True)
class CampaignRow[Row]:
    row: Row
    findings: tuple[RepairFinding, ...]
    receipts: tuple[RepairReceipt, ...]


async def run_repair_source(
    plan: SourceRepairPlan,
    *,
    input_sha256: str,
    rows: Iterable[Row],
    identify: Callable[[Row], RepairIdentity],
    stages: Mapping[str, RepairStage[Row]],
) -> AsyncIterator[CampaignRow[Row]]:
    """Apply a source plan to decoded rows; the caller verifies artifact bytes and owns I/O.

    Run every detector against the current row. A failed repair leaves it
    unchanged for later checks. Only a verified replacement with matching source
    and digest becomes the next stage's input. Invalid adapter results fail the
    run instead of becoming publishable rows.
    """
    if input_sha256 != plan.input_sha256:
        raise ValueError("Source artifact does not match the configured input digest")
    selected = []
    for repair_id in plan.repairs:
        stage = stages.get(repair_id)
        if stage is None:
            raise ValueError(f"Unknown repair ID: {repair_id}")
        if stage.row_kind != plan.row_kind:
            raise ValueError(f"Repair {repair_id} does not support row kind {plan.row_kind}")
        selected.append((repair_id, stage))

    for row in rows:
        findings, receipts = [], []
        for repair_id, stage in selected:
            identity = identify(row)
            action = await stage.detect(row)
            if identify(row) != identity:
                raise ValueError(f"Detector {repair_id} mutated its input")
            if action is None:
                continue
            finding = action.finding
            if (finding.repair_id, finding.repair_version, finding.source, finding.input_sha256) != (
                repair_id,
                stage.version,
                identity.source,
                identity.sha256,
            ):
                raise ValueError(f"Finding from {repair_id} does not match its input")
            findings.append(finding)
            if plan.mode == "detect":
                continue
            result = await action.verify()
            if identify(row) != identity:
                raise ValueError(f"Repair {repair_id} mutated its input")
            receipt = result.receipt
            if receipt.finding != finding:
                raise ValueError(f"Receipt from {repair_id} does not match its finding")
            receipts.append(receipt)
            if receipt.status != RepairStatus.VERIFIED:
                if result.replacement is not None:
                    raise ValueError(f"Unverified repair {repair_id} returned a replacement")
                continue
            if result.replacement is None:
                raise ValueError(f"Verified repair {repair_id} did not return a replacement")
            output = identify(result.replacement)
            if output.source != identity.source or output.sha256 != receipt.output_sha256 or output == identity:
                raise ValueError(f"Verified repair {repair_id} returned the wrong replacement")
            row = result.replacement
        yield CampaignRow(row, tuple(findings), tuple(receipts))
