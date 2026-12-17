# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select and chain verified repairs for one source from a campaign configuration."""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from taskcompendium.models import Source
from taskcompendium.pipeline.repair_records import SHA256, RepairFinding, RepairReceipt, RepairStatus

Row = TypeVar("Row")
type RepairMode = Literal["detect", "repair"]


class SourceRepairPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_sha256: SHA256
    row_kind: str
    repairs: tuple[str, ...] = Field(min_length=1)
    mode: RepairMode = "detect"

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
    repair_id: str
    row_kind: str
    version: str
    detect: Callable[[Row], Awaitable[DetectedRepair[Row] | None]]


@dataclass(frozen=True)
class CampaignRow[Row]:
    row: Row
    findings: tuple[RepairFinding, ...]
    receipts: tuple[RepairReceipt, ...]


class RowRepair[Row](Protocol):
    """One repair or an ordered composition of repairs in the same row domain."""

    @property
    def row_kind(self) -> str: ...

    async def __call__(self, row: Row, *, mode: RepairMode) -> CampaignRow[Row]: ...


@dataclass(frozen=True)
class BoundRepair[Row]:
    """A detector bound to its repair ID and the adapter's row identity function."""

    stage: RepairStage[Row]
    identify: Callable[[Row], RepairIdentity]

    @property
    def repair_id(self) -> str:
        return self.stage.repair_id

    @property
    def row_kind(self) -> str:
        return self.stage.row_kind

    async def __call__(self, row: Row, *, mode: RepairMode) -> CampaignRow[Row]:
        identity = self.identify(row)
        action = await self.stage.detect(row)
        if self.identify(row) != identity:
            raise ValueError(f"Detector {self.repair_id} mutated its input")
        if action is None:
            return CampaignRow(row, (), ())
        finding = action.finding
        if (finding.repair_id, finding.repair_version, finding.source, finding.input_sha256) != (
            self.repair_id,
            self.stage.version,
            identity.source,
            identity.sha256,
        ):
            raise ValueError(f"Finding from {self.repair_id} does not match its input")
        if mode == "detect":
            return CampaignRow(row, (finding,), ())
        result = await action.verify()
        if self.identify(row) != identity:
            raise ValueError(f"Repair {self.repair_id} mutated its input")
        receipt = result.receipt
        if receipt.finding != finding:
            raise ValueError(f"Receipt from {self.repair_id} does not match its finding")
        if receipt.status != RepairStatus.VERIFIED:
            if result.replacement is not None:
                raise ValueError(f"Unverified repair {self.repair_id} returned a replacement")
            return CampaignRow(row, (finding,), (receipt,))
        if result.replacement is None:
            raise ValueError(f"Verified repair {self.repair_id} did not return a replacement")
        output = self.identify(result.replacement)
        if output.source != identity.source or output.sha256 != receipt.output_sha256 or output == identity:
            raise ValueError(f"Verified repair {self.repair_id} returned the wrong replacement")
        return CampaignRow(result.replacement, (finding,), (receipt,))


@dataclass(frozen=True)
class RepairChain[Row]:
    """Run compatible repair objects in order; chains can themselves be stages."""

    row_kind: str
    repairs: Sequence[RowRepair[Row]]

    def __post_init__(self) -> None:
        repairs = tuple(self.repairs)
        if any(repair.row_kind != self.row_kind for repair in repairs):
            raise ValueError(f"All repairs must support row kind {self.row_kind}")
        object.__setattr__(self, "repairs", repairs)

    async def __call__(self, row: Row, *, mode: RepairMode) -> CampaignRow[Row]:
        findings, receipts = [], []
        for repair in self.repairs:
            result = await repair(row, mode=mode)
            row = result.row
            findings.extend(result.findings)
            receipts.extend(result.receipts)
        return CampaignRow(row, tuple(findings), tuple(receipts))


def build_repair_chain(
    plan: SourceRepairPlan,
    *,
    identify: Callable[[Row], RepairIdentity],
    stages: Mapping[str, RepairStage[Row]],
) -> RepairChain[Row]:
    """Resolve allowed repair IDs once, before any rows are processed."""
    selected = []
    for repair_id in plan.repairs:
        stage = stages.get(repair_id)
        if stage is None:
            raise ValueError(f"Unknown repair ID: {repair_id}")
        if stage.repair_id != repair_id:
            raise ValueError(f"Configured ID {repair_id} does not match repair {stage.repair_id}")
        if stage.row_kind != plan.row_kind:
            raise ValueError(f"Repair {repair_id} does not support row kind {plan.row_kind}")
        selected.append(BoundRepair(stage, identify))
    return RepairChain(plan.row_kind, selected)


async def run_repair_source(
    plan: SourceRepairPlan,
    *,
    input_sha256: str,
    rows: Iterable[Row],
    identify: Callable[[Row], RepairIdentity],
    stages: Mapping[str, RepairStage[Row]],
) -> AsyncIterator[CampaignRow[Row]]:
    """Apply a bound chain to decoded rows; callers verify artifact bytes and own I/O."""
    if input_sha256 != plan.input_sha256:
        raise ValueError("Source artifact does not match the configured input digest")
    chain = build_repair_chain(plan, identify=identify, stages=stages)
    for row in rows:
        yield await chain(row, mode=plan.mode)
