# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Automatic gap intake: detected gaps become typed improve work items (DESIGN section 5).

Typed producers detect gaps that require a change and open typed work items — agents stop
inventing one-off remedies. A no-op determination never becomes a work item. Every work
item is keyed by its intake identity (idempotent across repeated and concurrent scans),
carries no candidate pin or version, and resolves through exactly one path: the allowlisted
class ``route_gap`` selects, or an Excluded landing with typed Reasons. There is no third
path.
"""

from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.census_binding import ActorCensusReceipt
from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ExpectedSelection,
    Improvement,
    ImprovementChange,
    IngestConfig,
    IngestMode,
    UpstreamPin,
)

PREFLIGHT_PRODUCER = "atlas-improve-preflight"
"""The improve preflight's producer identity in the gap records it opens."""


class ImprovementGapKind(StrEnum):
    """The closed gap-kind enum; a kind is routable only through :func:`route_gap`."""

    RECEIPT_BINDING_STALE = "receipt-binding-stale"
    """A served receipt binding does not reconcile with the served declaration pin."""
    RECEIPT_PIN_MISMATCH = "receipt-pin-mismatch"
    """A census or equivalent receipt is bound to an older pin than the declaration's."""
    AUDIT_FINDING = "audit-finding"
    """A declaration-audit finding naming a receipt/pin pair the canonical layer does not carry."""
    MEASURED_COMPONENT_CHANGE = "measured-component-change"
    """A drift-gate component change with demonstrated effect."""


class GapEvidenceRef(BaseModel):
    """One evidence citation: the gap record cites its evidence by digest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uri: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReceiptBindingGap(BaseModel):
    """The mismatched binding a receipt-kind gap cites (the design's typed evidence links)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    declared_pin: ExpectedSelection
    """The census binding the served declaration selects (its own ``actor_census_input`` pin)."""
    bound_pin: ExpectedSelection
    """The dataset pin the receipt family's recorded inputs bind."""
    receipt_digest: str
    """The canonical digest of the mismatched receipt document."""
    receipt_evidence: str
    """The receipt's own pinned evidence identity (the ``input.evidence_url``)."""
    declaration_sha256: str
    """The digest of the served declaration document the mismatch was measured against."""


class MeasuredComponent(BaseModel):
    """The measured change an audit/drift gap names, routed against the class allowlist."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_paths: tuple[str, ...] = ()
    """The dotted TaskSpec field paths the measurement found changed."""
    ruled_row_set: bool = False
    """The gap names a ruling-backed row set (a drop the document already rules)."""

    @model_validator(mode="after")
    def names_a_change(self) -> "MeasuredComponent":
        if not self.field_paths and not self.ruled_row_set:
            raise ValueError("a measured component names a changed field path or a ruling-backed row set")
        return self


class ImprovementGap(BaseModel):
    """The typed gap record one producer opens (the design's work-item evidence)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(min_length=1)
    intended_use: IntendedUse
    expected_served: ExpectedSelection
    gap_kind: ImprovementGapKind
    evidence_identity: str = Field(min_length=1)
    """The pinned definition/evidence identity that keys the intake (unique per gap)."""
    producer: str = Field(min_length=1)
    receipt_binding: ReceiptBindingGap | None = None
    measured_component: MeasuredComponent | None = None
    evidence: tuple[GapEvidenceRef, ...] = ()

    @model_validator(mode="after")
    def kind_payload(self) -> "ImprovementGap":
        """Receipt kinds carry the binding payload; component kinds carry the measurement."""
        receipt_kind = self.gap_kind in (
            ImprovementGapKind.RECEIPT_BINDING_STALE,
            ImprovementGapKind.RECEIPT_PIN_MISMATCH,
        )
        if receipt_kind:
            if self.receipt_binding is None:
                raise ValueError(f"{self.gap_kind.value} carries the mismatched binding's typed evidence")
            if self.measured_component is not None:
                raise ValueError(f"{self.gap_kind.value} does not carry a measured component")
        else:
            if self.measured_component is None:
                raise ValueError(f"{self.gap_kind.value} carries the measured component's typed evidence")
            if self.receipt_binding is not None:
                raise ValueError(f"{self.gap_kind.value} does not carry a receipt binding")
        return self

    def intake_identity(self) -> str:
        """The idempotency key: (source, expected served selection, gap kind, evidence identity)."""
        return canonical_sha256(
            {
                "source_id": self.source_id,
                "intended_use": self.intended_use.value,
                "expected_served": self.expected_served.model_dump(mode="json"),
                "gap_kind": self.gap_kind.value,
                "evidence_identity": self.evidence_identity,
            }
        )


class ImproveRoute(BaseModel):
    """The allowlisted class the gap resolves through."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    change: ImprovementChange


class ExcludeRoute(BaseModel):
    """No allowlisted class fits the measured change: the source ends Excluded with a typed Reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(min_length=1)


def _under_path(prefix: str, path: str) -> bool:
    """The dotted field-path prefix match the class allowlist uses (``improve_diff`` semantics)."""
    return path == prefix or path.startswith(prefix + ".")


def route_paths(paths: tuple[str, ...]) -> ImprovementChange | None:
    """The allowlisted class that owns a measured component's changed field paths.

    A class fits the component only when every changed path sits inside the class's allowed
    prefixes (the same surface the diff checks per row). The grader-environment docker
    fields sit in both surfaces, so a purely grader-side component routes to
    ``grader-repair`` (DESIGN section 2.2) and anything else inside the environment surface
    routes to ``environment-rebuild``; content outside the reserved surfaces is row
    content. A change no single class's surface covers has no class.
    """
    if not paths:
        return None
    environment_surface = ALLOWED_FIELD_PREFIXES[ImprovementChange.ENVIRONMENT_REBUILD]
    grader = ALLOWED_FIELD_PREFIXES[ImprovementChange.GRADER_REPAIR][0]
    inside_environment = all(any(_under_path(prefix, path) for prefix in environment_surface) for path in paths)
    inside_grader = all(_under_path(grader, path) for path in paths)
    if inside_grader:
        return ImprovementChange.GRADER_REPAIR
    if inside_environment:
        return ImprovementChange.ENVIRONMENT_REBUILD
    reserved = (*environment_surface, grader)
    if not any(any(_under_path(prefix, path) for prefix in reserved) for path in paths):
        return ImprovementChange.ROW_CONTENT_REPAIR
    return None


def route_gap(gap: ImprovementGap) -> ImproveRoute | ExcludeRoute:
    """The pure routing function: an allowlisted class or exclusion — no third path."""
    if gap.gap_kind in (ImprovementGapKind.RECEIPT_BINDING_STALE, ImprovementGapKind.RECEIPT_PIN_MISMATCH):
        # Served bytes are unchanged by definition: the binding reconciles through the class.
        return ImproveRoute(change=ImprovementChange.BINDING_RECONCILIATION)
    component = gap.measured_component
    assert component is not None
    if component.ruled_row_set and not component.field_paths:
        return ImproveRoute(change=ImprovementChange.RULED_ROW_EXCLUSION)
    change = route_paths(component.field_paths)
    if change is None:
        return ExcludeRoute(
            reason=(
                f"{gap.gap_kind.value}: no allowlisted class fits the measured change "
                f"{component.field_paths}; exclude the source with a typed Reason and run atlas-repair"
            )
        )
    return ImproveRoute(change=change)


def binding_reconciliation_config(
    gap: ImprovementGap, *, converter_module: str, cluster: str, upstream_path: str
) -> IngestConfig:
    """The Git-cut work item: the reviewed improve config template a binding gap prepares.

    The config's upstream pin re-states the served pin byte-for-byte and its evidence cites
    the gap record; the config carries no candidate pin or version and spends nothing.
    """
    route = route_gap(gap)
    if not isinstance(route, ImproveRoute) or route.change is not ImprovementChange.BINDING_RECONCILIATION:
        raise ValueError("only a receipt-binding gap prepares a binding-reconciliation config template")
    return IngestConfig(
        source_id=gap.source_id,
        upstream=UpstreamPin(
            repository=gap.expected_served.dataset_id,
            revision=gap.expected_served.dataset_revision,
            path=upstream_path,
        ),
        intended_use=(gap.intended_use,),
        converter_module=converter_module,
        cluster=cluster,
        mode=IngestMode.IMPROVE,
        improvement=Improvement(changes=(ImprovementChange.BINDING_RECONCILIATION,), evidence=gap.evidence_identity),
    )


def receipt_binding_gap(
    *,
    source_id: str,
    intended_use: IntendedUse,
    declaration: Mapping,
    receipt: ActorCensusReceipt | None,
    producer: str,
    declaration_sha256: str,
) -> ImprovementGap | None:
    """The improve preflight producer: a stale served receipt binding opens the typed gap.

    The served census receipt family must bind the census pin the declaration selects (its
    own ``actor_census_input``): a receipt whose recorded binding points elsewhere is a
    stale or superseded receipt family and opens a ``RECEIPT_BINDING_STALE`` gap citing the
    mismatch by digest. A reconciled family, an unmeasured source, or a declaration that
    selects no census binding opens nothing — a no-op determination never becomes a work
    item.
    """
    selected = declaration.get("actor_census_input")
    if receipt is None or selected is None:
        return None
    declared = ExpectedSelection(dataset_id=selected["dataset_id"], dataset_revision=selected["dataset_revision"])
    bound = ExpectedSelection(dataset_id=receipt.input.dataset_id, dataset_revision=receipt.input.dataset_revision)
    if bound == declared:
        return None
    return ImprovementGap(
        source_id=source_id,
        intended_use=intended_use,
        expected_served=ExpectedSelection(
            dataset_id=declaration["dataset_id"], dataset_revision=declaration["dataset_revision"]
        ),
        gap_kind=ImprovementGapKind.RECEIPT_BINDING_STALE,
        evidence_identity=receipt.input.evidence_url,
        producer=producer,
        receipt_binding=ReceiptBindingGap(
            declared_pin=declared,
            bound_pin=bound,
            receipt_digest=canonical_sha256(receipt.model_dump(mode="json")),
            receipt_evidence=receipt.input.evidence_url,
            declaration_sha256=declaration_sha256,
        ),
    )
