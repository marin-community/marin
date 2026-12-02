# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compose immutable qualification passes without replacing their source plans."""

import argparse
import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from finestore.rl.curation import RuledTaskExclusion
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.exposure_probe import seal, seal_bytes
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_admission import (
    DefinitionAdmission,
    read_admissions,
)
from experiments.post_training.task_curation.release_stages.reverification_deferral import (
    ReverificationDeferral,
    read_deferrals,
)
from experiments.post_training.task_curation.release_stages.reverification_index import (
    QualificationSelection,
    ReverificationIndex,
    collect_index,
    read_conclusive_selection,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan

MAX_CATALOG_DEPTH = 64


class QualificationCatalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-qualification-catalog-v1"] = "atlas-definition-qualification-catalog-v1"
    previous: ArtifactRef
    addition: ArtifactRef


class QualificationAdmissionCatalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-qualification-admission-catalog-v1"] = (
        "atlas-definition-qualification-admission-catalog-v1"
    )
    previous: ArtifactRef
    request: ArtifactRef


class QualificationDeferralCatalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-qualification-deferral-v1"] = "atlas-definition-qualification-deferral-v1"
    previous: ArtifactRef
    request: ArtifactRef


@dataclass(frozen=True)
class QualificationPass:
    reference: ArtifactRef
    index: ReverificationIndex
    plan: ReverificationPlan
    selected: tuple[str, ...] | None = None

    @property
    def source_ids(self) -> set[str]:
        if self.selected is not None:
            return set(self.selected)
        return (
            {source.source_id for source in self.plan.sources}
            | set(self.index.demotions)
            | set(self.index.planned_pending)
            | set(self.index.excluded)
            | set(self.index.deferred)
        )


@dataclass(frozen=True)
class Qualifications:
    authority: ArtifactRef
    passes: tuple[QualificationPass, ...]
    deferrals: dict[str, ReverificationDeferral] = field(default_factory=dict)
    archived_exclusions: dict[str, tuple[RuledTaskExclusion, ...]] = field(default_factory=dict)
    deferral_resolutions: dict[str, ArtifactRef] = field(default_factory=dict)
    admissions: dict[str, DefinitionAdmission] = field(default_factory=dict)

    @property
    def owners(self) -> dict[str, QualificationPass]:
        return {source_id: entry for entry in self.passes for source_id in entry.source_ids}

    @property
    def unavailable(self) -> dict[str, tuple[ArtifactRef, str]]:
        """A newer unavailable check blocks fallback until a later source decision."""
        result = {}
        for entry in self.passes:
            for source_id in entry.source_ids:
                result.pop(source_id, None)
            result.update({key: (entry.reference, detail) for key, detail in entry.index.unavailable.items()})
        for source_id in self.admissions:
            result.pop(source_id, None)
        return result

    @property
    def row_exclusions(self) -> dict[str, tuple[RuledTaskExclusion, ...]]:
        """Retain every task ruling, including after a source receives a later qualification."""
        result: dict[str, dict[str, RuledTaskExclusion]] = {}
        groups = list(self.archived_exclusions.items())
        for entry in self.passes:
            groups.extend((source_id, row.row_exclusions) for source_id, row in entry.index.qualified.items())
            groups.extend((source_id, row.required_exclusions) for source_id, row in entry.index.deferred.items())
        for source_id, rows in groups:
            current = result.setdefault(source_id, {})
            for row in rows:
                if row.task_id in current and current[row.task_id] != row:
                    raise ValueError("Qualification catalog contains conflicting task exclusion rulings")
                current[row.task_id] = row
        return {source_id: tuple(rows.values()) for source_id, rows in result.items() if rows}


def read_qualification_index(reference: ArtifactRef) -> QualificationPass:
    """Reconstruct a complete successful pass from its original paired evidence."""
    document = read_ref(reference)
    if document.get("kind") == "atlas-definition-conclusive-selection-v1":
        selection = QualificationSelection.model_validate(document)
        index = read_conclusive_selection(selection)
        return QualificationPass(
            reference, index, ReverificationPlan.model_validate(read_ref(index.plan)), selection.source_ids
        )
    index = ReverificationIndex.model_validate(document)
    if index.blocked or collect_index(index.plan, index.preparation, index.controls, index.corrections) != index:
        raise ValueError("Definition qualifications are blocked or differ from their paired evidence")
    return QualificationPass(reference, index, ReverificationPlan.model_validate(read_ref(index.plan)))


def read_qualifications(reference: ArtifactRef) -> Qualifications:
    """Validate the append-only chain and select each source's latest participating pass."""
    chain, events, visited = reference, [], set()
    for _ in range(MAX_CATALOG_DEPTH):
        identity = (chain.uri, chain.sha256)
        if identity in visited:
            raise ValueError("Qualification catalog repeats an authority reference")
        visited.add(identity)
        document = read_ref(chain)
        if document.get("kind") in {
            "atlas-definition-qualification-index-v1",
            "atlas-definition-conclusive-selection-v1",
        }:
            entries = [read_qualification_index(chain)]
            break
        event = (
            QualificationDeferralCatalog.model_validate(document)
            if document.get("kind") == "atlas-definition-qualification-deferral-v1"
            else (
                QualificationAdmissionCatalog.model_validate(document)
                if document.get("kind") == "atlas-definition-qualification-admission-catalog-v1"
                else QualificationCatalog.model_validate(document)
            )
        )
        events.append(event)
        chain = event.previous
    else:
        raise ValueError("Qualification catalog exceeds the bounded history depth")
    deferred = dict(entries[0].index.deferred)
    resolutions: dict[str, ArtifactRef] = {}
    archived: dict[str, tuple[RuledTaskExclusion, ...]] = {}
    admissions: dict[str, DefinitionAdmission] = {}
    for event in reversed(events):
        if isinstance(event, QualificationAdmissionCatalog):
            for source_id, row in read_admissions(event.request).items():
                owner = next((entry for entry in entries if source_id in entry.index.unavailable), None)
                if owner is None:
                    raise ValueError("A carried admission requires its unavailable check in the catalog")
                admissions[source_id] = row
            continue
        if isinstance(event, QualificationDeferralCatalog):
            for source_id, row in read_deferrals(event.request).items():
                deferred[source_id] = row
                resolutions.pop(source_id, None)
                archived[source_id] = (*archived.get(source_id, ()), *row.required_exclusions)
            continue
        if any(event.addition == entry.reference for entry in entries):
            raise ValueError("Qualification catalog repeats a completed pass")
        entry = read_qualification_index(event.addition)
        entries.append(entry)
        for source_id in entry.source_ids:
            if source_id in entry.index.deferred:
                deferred[source_id] = entry.index.deferred[source_id]
                resolutions.pop(source_id, None)
            elif source_id in entry.index.qualified or source_id in entry.index.demotions:
                resolutions[source_id] = entry.reference
    return Qualifications(reference, tuple(entries), deferred, archived, resolutions, admissions)


def publish_catalog(previous: ArtifactRef, addition: ArtifactRef, output_root: str) -> ArtifactRef:
    """Append one fully verified pass; retain every previous index and plan unchanged."""
    existing = read_qualifications(previous)
    if any(addition == entry.reference for entry in existing.passes):
        raise ValueError("Qualification pass is already in this catalog")
    read_qualification_index(addition)
    document = QualificationCatalog(previous=previous, addition=addition).model_dump(mode="json")
    return seal(str(StoragePath(output_root) / (canonical_sha256(document) + ".json")), document)


def deferral_catalog(previous: ArtifactRef, request: ArtifactRef) -> QualificationDeferralCatalog:
    """Bind an early hold to existing qualified inputs and already ruled task exclusions."""
    existing = read_qualifications(previous)
    for source_id, row in read_deferrals(request).items():
        prior = existing.deferrals.get(source_id)
        if prior is not None and prior.ruling == row.ruling and source_id in existing.deferral_resolutions:
            raise ValueError("A later qualification decision already superseded this staged ruling")
        owner = existing.owners.get(source_id)
        qualified = owner.index.qualified.get(source_id) if owner else None
        baseline_matches = qualified is not None and qualified.current_input == row.current_input
        held_matches = prior == row or (
            prior is not None
            and prior == row.model_copy(update={"publication_job": prior.publication_job, "ruling": prior.ruling})
            and read_ref(ArtifactRef.model_validate(row.ruling.model_dump())).get("retry_of")
            == prior.model_dump(mode="json")
        )
        if (
            not (baseline_matches or held_matches)
            or existing.row_exclusions.get(source_id, ()) != row.required_exclusions
        ):
            raise ValueError("Qualification deferral does not bind its existing qualified input and task rulings")
    return QualificationDeferralCatalog(previous=previous, request=request)


def publish_deferrals(previous: ArtifactRef, request: ArtifactRef, output_root: str) -> ArtifactRef:
    request = stage_deferral_request(request, output_root)
    candidate = deferral_catalog(previous, request).model_dump(mode="json")
    return seal(str(StoragePath(output_root) / (canonical_sha256(candidate) + ".json")), candidate)


def admission_catalog(previous: ArtifactRef, request: ArtifactRef) -> QualificationAdmissionCatalog:
    """Bind a ruled sealed-admission carry to its unavailable check in the catalog."""
    existing = read_qualifications(previous)
    for source_id, row in read_admissions(request).items():
        owner = next((entry for entry in reversed(existing.passes) if source_id in entry.index.unavailable), None)
        if owner is None or row.plan != owner.index.plan:
            raise ValueError(f"A carried admission requires its unavailable check in the same pass: {source_id}")
        if source_id not in existing.unavailable:
            raise ValueError(f"A later qualification decision already supersedes this carry: {source_id}")
    return QualificationAdmissionCatalog(previous=previous, request=request)


def stage_admission_request(reference: ArtifactRef, output_root: str) -> ArtifactRef:
    """Archive the exact request bytes beside the catalog before publishing a worker dependency."""
    read_admissions(reference)
    raw = StoragePath(reference.uri).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise ValueError("Admission request changed while staging its sealed bytes")
    return seal_bytes(str(StoragePath(output_root) / "requests" / (reference.sha256 + ".json")), raw)


def publish_admissions(previous: ArtifactRef, request: ArtifactRef, output_root: str) -> ArtifactRef:
    request = stage_admission_request(request, output_root)
    candidate = admission_catalog(previous, request).model_dump(mode="json")
    return seal(str(StoragePath(output_root) / (canonical_sha256(candidate) + ".json")), candidate)


def stage_deferral_request(reference: ArtifactRef, output_root: str) -> ArtifactRef:
    """Archive the exact request bytes beside the catalog before publishing a worker dependency."""
    read_deferrals(reference)
    raw = StoragePath(reference.uri).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise ValueError("Deferral request changed while staging its sealed bytes")
    return seal_bytes(str(StoragePath(output_root) / "requests" / (reference.sha256 + ".json")), raw)


class DeferralRequestRelocation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    original: ArtifactRef
    staged: ArtifactRef


class QualificationCatalogRelocation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-qualification-request-relocation-v1"] = "atlas-qualification-request-relocation-v1"
    original: ArtifactRef
    staged: ArtifactRef
    requests: tuple[DeferralRequestRelocation, ...]


def regionalize_deferral_requests(reference: ArtifactRef, output_root: str) -> ArtifactRef:
    """Rebuild catalog envelopes with staged request locations and identical qualification decisions."""
    original = read_qualifications(reference)
    relocations = []

    def stage(current: ArtifactRef) -> ArtifactRef:
        document = read_ref(current)
        if document.get("kind") in {
            "atlas-definition-qualification-index-v1",
            "atlas-definition-conclusive-selection-v1",
        }:
            return current
        event = (
            QualificationDeferralCatalog.model_validate(document)
            if document.get("kind") == "atlas-definition-qualification-deferral-v1"
            else QualificationCatalog.model_validate(document)
        )
        changes = {"previous": stage(event.previous)}
        if isinstance(event, QualificationDeferralCatalog):
            staged = stage_deferral_request(event.request, output_root)
            relocations.append(DeferralRequestRelocation(original=event.request, staged=staged))
            changes["request"] = staged
        candidate = event.model_copy(update=changes).model_dump(mode="json")
        return seal(str(StoragePath(output_root) / (canonical_sha256(candidate) + ".json")), candidate)

    staged = stage(reference)
    if replace(original, authority=staged) != read_qualifications(staged):
        raise ValueError("Staged qualification catalog changed decisions or proof provenance")
    receipt = QualificationCatalogRelocation(original=reference, staged=staged, requests=tuple(relocations))
    document = receipt.model_dump(mode="json")
    seal(str(StoragePath(output_root) / "relocations" / (canonical_sha256(document) + ".json")), document)
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-ref", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--addition-ref", type=Path)
    action.add_argument("--deferrals-ref", type=Path)
    action.add_argument("--admissions-ref", type=Path)
    action.add_argument("--regionalize-deferrals", action="store_true")
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    previous = ArtifactRef.model_validate_json(args.previous_ref.read_text())
    addition = ArtifactRef.model_validate_json(args.addition_ref.read_text()) if args.addition_ref else None
    deferrals = ArtifactRef.model_validate_json(args.deferrals_ref.read_text()) if args.deferrals_ref else None
    admissions = ArtifactRef.model_validate_json(args.admissions_ref.read_text()) if args.admissions_ref else None
    if args.write:
        # The submission module imports the build gate, which consumes this catalog.
        from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
            require_clean_landed_checkout,
        )

        require_clean_landed_checkout()
        reference = (
            regionalize_deferral_requests(previous, args.artifact_root)
            if args.regionalize_deferrals
            else (
                publish_catalog(previous, addition, args.artifact_root)
                if addition is not None
                else (
                    publish_admissions(previous, admissions, args.artifact_root)
                    if admissions is not None
                    else publish_deferrals(previous, deferrals, args.artifact_root)
                )
            )
        )
        args.output.write_text(reference.model_dump_json() + "\n")
        return
    if args.regionalize_deferrals:
        parser.error("--regionalize-deferrals requires --write")
    if admissions is not None:
        candidate = admission_catalog(previous, admissions)
        args.output.write_text(candidate.model_dump_json(indent=2) + "\n")
        print("Read-only: validated ruled sealed-admission carries")
        return
    if deferrals is not None:
        candidate = deferral_catalog(previous, deferrals)
        args.output.write_text(candidate.model_dump_json(indent=2) + "\n")
        print("Read-only: validated explicit source deferrals")
        return
    existing = read_qualifications(previous)
    new = read_qualification_index(addition)
    if any(entry.reference == addition for entry in existing.passes):
        raise ValueError("Qualification pass is already in this catalog")
    candidate = QualificationCatalog(previous=previous, addition=addition)
    args.output.write_text(candidate.model_dump_json(indent=2) + "\n")
    print(f"Read-only: {len(existing.passes)} existing passes; {len(new.source_ids)} sources in the addition")


if __name__ == "__main__":
    main()
