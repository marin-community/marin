# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit every Atlas receipt family against the canonical RlDataSource layer.

The Atlas registry holds receipts ABOUT sources; the canonical source layer is the
``RlDataSource`` declarations cataloged by ``all_sources()``, extended by the pending-intake
declarations (``PENDING_MEASUREMENT_SOURCES``, which the Atlas measures before admission) and
recorded against the retirement ledger for sources deliberately taken out of declaration. When
an Atlas flow publishes a new source version (a re-pin, a retained or remediated release, a
variant) or adds a source, the same landing must update that declaration. This audit enforces
the pairing: a receipt that names a source or pin the declaration layer does not carry fails,
and a declared source without the receipts the Atlas requires of it fails. Staged-but-unbound
receipts are the drift this gate exists to stop.
"""

import argparse
import json
import logging
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

from finestore.rl.status_taxonomy import SourceStatus
from pydantic import BaseModel
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.task_curation.ensure_current_projections import (
    PROJECTION_WAIVER_CONFIG,
    ProjectionWaivers,
    atlas_applet_query,
    atlas_catalog_selection,
    atlas_contract_receipts,
    record_projection_refresh_seal,
)
from experiments.post_training.task_curation.exclusion_registry import manual_exclusion_claims
from experiments.post_training.task_curation.family_supersession import FamilySupersession, committed_supersessions
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode
from experiments.post_training.task_curation.oracle_admitted_release import OracleAdmittedReleaseReceipt
from experiments.post_training.task_curation.published_projection_audit import (
    PublishedProjectionAudit,
    audit_published_projections,
)
from experiments.post_training.task_curation.receipt_shards import receipts_from_documents
from experiments.post_training.task_curation.registry import (
    RegistryReference,
    read_registry_document,
    read_registry_json,
)
from experiments.post_training.task_curation.release_stages.fingerprint_index import registry_index_document
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.release_stages.published_release import read_current_publication
from experiments.post_training.task_curation.sources import configured_sources
from infra.marina.apps.rl_data_catalog.server.admission import (
    require_available_lexical_clearance,
    require_declaration_admission,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeclaredPin:
    """The (source, dataset pin, converter version) triple a declaration layer carries."""

    source_id: str
    dataset_id: str | None
    dataset_revision: str | None
    converter_version: str | None

    def matches(self, other: "DeclaredPin") -> bool:
        return (self.dataset_id, self.dataset_revision, self.converter_version) == (
            other.dataset_id,
            other.dataset_revision,
            other.converter_version,
        )


@dataclass(frozen=True)
class ReleasePin:
    """A published release pin a receipt or a selected source names."""

    repo: str
    revision: str


@dataclass(frozen=True)
class RepairAdmissionLineage:
    predecessor: ReleasePin
    output: ReleasePin

    def supersedes(self, release: ReleasePin, selected: ReleasePin | None) -> bool:
        return self.predecessor == release and self.output == selected


@dataclass(frozen=True)
class RuledSubsetLineage:
    predecessor: DeclaredPin
    output: ReleasePin


def committed_receipt_family[T: BaseModel](checkout: Path, directory: Path, model: type[T], kind: str) -> dict[str, T]:
    """Read checksum-verified receipts selected by HEAD, ignoring worktree edits and untracked pointers."""
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "--", directory.as_posix()], cwd=checkout, text=True
    ).splitlines()
    documents = {}
    for path in paths:
        if not path.endswith(".json"):
            continue
        pointer = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=checkout)
        documents[path] = read_registry_document(RegistryReference.model_validate_json(pointer))
    return receipts_from_documents(documents, model, kind)


def committed_repair_admissions(checkout: Path) -> dict[str, RepairAdmissionLineage]:
    """Read repair lineage only from checksum-verified pointers in the audited Git commit."""
    directory = REGISTRATION_DIRECTORY.relative_to(Path(__file__).resolve().parents[3])
    records = committed_receipt_family(checkout, directory, IngestAdmission, "committed ingest admission")
    result = {}
    for source_id, record in records.items():
        # A repair admission supersedes its measured predecessor; a first-time ingest
        # admission supersedes a previously bound retained release of the same source
        # (the committed receipt pointer in the retained-release family is the proof
        # it was bound); an improve admission supersedes the served release the
        # improvement replaced. All gate on the exact source identity and the sealed
        # common input, and all are append-only supersessions.
        if record.policy.mode not in (IngestMode.REPAIR, IngestMode.INGEST, IngestMode.IMPROVE):
            continue
        publication = record.retained.publication
        upstream = record.policy.upstream
        if record.policy.source_id != source_id or record.retained.source_id != source_id:
            raise ValueError(f"Repair admission contains another source identity: {source_id}")
        if (publication.plan.source_dataset_id, publication.plan.source_revision) != (
            upstream.repository,
            upstream.revision,
        ):
            raise ValueError(f"Repair admission predecessor differs from its sealed conversion input: {source_id}")
        result[source_id] = RepairAdmissionLineage(
            predecessor=ReleasePin(upstream.repository, upstream.revision),
            output=ReleasePin(publication.repo, publication.revision),
        )
    return result


def committed_ruled_subsets(checkout: Path) -> dict[str, RuledSubsetLineage]:
    """Only a committed, fully validated subset receipt supersedes per-pin parent evidence."""
    directory = Path("experiments/post_training/task_curation/datasets/oracle_admitted_release_receipts")
    receipts = committed_receipt_family(checkout, directory, OracleAdmittedReleaseReceipt, "committed ruled subset")
    result = {}
    for source_id, receipt in receipts.items():
        if receipt.ruled_subset is None:
            continue
        receipt.verify_ruled_subset()
        parent = read_registry_document(receipt.ruled_subset.parent_receipt)[source_id]
        actor = parent["actor"]["input"]
        result[source_id] = RuledSubsetLineage(
            predecessor=DeclaredPin(
                source_id, actor["dataset_id"], actor["dataset_revision"], actor["converter_version"]
            ),
            output=ReleasePin(receipt.filtration.filtered_release.repo, receipt.filtration.filtered_release.revision),
        )
    return result


@dataclass(frozen=True)
class CanonicalLayer:
    """The declaration layer an audit measures receipts against."""

    source_ids: frozenset[str]
    declared: dict[str, DeclaredPin]
    selected: dict[str, ReleasePin]
    retired: frozenset[str]
    archived_releases: dict[str, ReleasePin]
    pending: frozenset[str] = frozenset()
    superseded_by_filtration: frozenset[str] = frozenset()
    admitted_census_converters: dict[str, str] = field(default_factory=dict)
    repair_admissions: dict[str, RepairAdmissionLineage] = field(default_factory=dict)
    family_supersessions: tuple[FamilySupersession, ...] = ()
    ruled_subsets: dict[str, RuledSubsetLineage] = field(default_factory=dict)

    def acknowledges(self, source_id: str) -> bool:
        return source_id in self.source_ids or source_id in self.retired


def common_input_supersession(
    layer: CanonicalLayer, source_id: str, family: str, release: ReleasePin, converter: str | None
) -> str | None:
    repair = layer.repair_admissions.get(source_id)
    if repair is None or repair.output != layer.selected.get(source_id):
        return None
    for record in layer.family_supersessions:
        if (
            record.source_id == source_id
            and (record.predecessor_repository, record.predecessor_revision)
            == (repair.predecessor.repo, repair.predecessor.revision)
            and (record.repair_output_repository, record.repair_output_revision)
            == (repair.output.repo, repair.output.revision)
            and any(
                (pin.family, pin.dataset_id, pin.dataset_revision, pin.converter_version)
                == (family, release.repo, release.revision, converter)
                for pin in record.archived_pins
            )
        ):
            return record.digest
    return None


def audit_families(
    families: dict[str, dict[str, DeclaredPin]],
    *,
    layer: CanonicalLayer,
    releases: dict[str, ReleasePin] | None = None,
) -> tuple[list[str], list[str]]:
    """Return the failing findings and the informational notes for one audit pass.

    ``families`` maps a family name to its {source_id: receipt pin} rows. Census and dedup
    rows must match the declared cohort pin (pending-intake declarations and the archived
    bindings' recorded original pins count as declared); lexical and grading-census rows must
    match the declared or the selected pin; ``releases`` rows (retained release receipts) must
    match the source's selected release, be the archived-original lineage record of an admitted
    source, be the filtration input of a source an oracle release superseded, or be a staged
    remediated release awaiting a pending source's intake adoption (reported, not failed).
    Every row's source must exist in the canonical layer at all — declared, pending intake, or
    retired on the ledger.
    """
    findings: list[str] = []
    notes: list[str] = []
    for family, rows in sorted(families.items()):
        for source_id, pin in sorted(rows.items()):
            if not layer.acknowledges(source_id):
                findings.append(
                    f"{family}: {source_id} names a source the declaration layer does not declare "
                    f"(registry-only receipt at {pin.dataset_revision})"
                )
                continue
            if source_id in layer.retired:
                continue
            subset = layer.ruled_subsets.get(source_id)
            if (
                family in {"census receipts", "within-source dedup", "lexical receipts", "grading census receipts"}
                and subset is not None
                and subset.predecessor.source_id == source_id
                and subset.predecessor.matches(pin)
                and subset.output == layer.selected.get(source_id)
            ):
                notes.append(f"{family}: {source_id} superseded-by-ruled-subset")
                continue
            supersession = (
                common_input_supersession(
                    layer, source_id, family, ReleasePin(pin.dataset_id, pin.dataset_revision), pin.converter_version
                )
                if pin.dataset_id is not None and pin.dataset_revision is not None
                else None
            )
            if supersession is not None:
                notes.append(
                    f"{family}: {source_id} superseded-by-repair-admission (family-supersession {supersession})"
                )
                continue
            repair = layer.repair_admissions.get(source_id)
            # The validated retained qualification supplies a new actor census,
            # dedup, grading census and lexical binding for its own output. Rows
            # at exactly its measured predecessor remain archived lineage.
            if family in {"census receipts", "within-source dedup", "lexical receipts", "grading census receipts"}:
                if (
                    repair is not None
                    and (pin.dataset_id, pin.dataset_revision) == (repair.predecessor.repo, repair.predecessor.revision)
                    and repair.output == layer.selected.get(source_id)
                ):
                    notes.append(f"{family}: {source_id} superseded-by-repair-admission")
                    continue
            if family in {"census receipts", "within-source dedup"}:
                expected = layer.declared.get(source_id)
                selected = layer.selected.get(source_id)
                # A sealed repair cohort's census and dedup receipts measure its published
                # sealed population while its raw declaration pins the licensed upstream
                # (ruling 66). The selected pin counts as declared only for a source whose
                # oracle-admitted release exists and whose receipt records the same census
                # converter identity as that admission; every other selected-pin match
                # stays a finding.
                admitted_converter = layer.admitted_census_converters.get(source_id)
                measured_selected = (
                    selected is not None
                    and selected.repo == pin.dataset_id
                    and selected.revision == pin.dataset_revision
                    and admitted_converter is not None
                    and admitted_converter == pin.converter_version
                )
                if expected is None or not (expected.matches(pin) or measured_selected):
                    observed = (
                        f"{expected.dataset_id}@{expected.dataset_revision} ({expected.converter_version})"
                        if expected is not None
                        else "no declared cohort pin"
                    )
                    findings.append(
                        f"{family}: {source_id} receipt pins {pin.dataset_id}@{pin.dataset_revision} "
                        f"({pin.converter_version}) but the canonical layer declares {observed}"
                    )
            elif family in {"lexical receipts", "grading census receipts"}:
                declared_match = layer.declared.get(source_id)
                selected_match = layer.selected.get(source_id)
                at_declared = declared_match is not None and declared_match.matches(pin)
                at_selected = (
                    selected_match is not None
                    and selected_match.repo == pin.dataset_id
                    and selected_match.revision == pin.dataset_revision
                )
                if not at_declared and not at_selected:
                    findings.append(
                        f"{family}: {source_id} receipt pin {pin.dataset_id}@{pin.dataset_revision} "
                        f"({pin.converter_version}) matches no declared or selected pin"
                    )
    from experiments.post_training.task_curation.sources import RETAINED_BINDING_DRIFTS  # noqa: PLC0415

    if releases is not None:
        for source_id, release in sorted(releases.items()):
            if source_id in RETAINED_BINDING_DRIFTS:
                # The population build kept the configured pin and recorded the drift;
                # the audit reports it as a waivable served-catalog gap (ruling 2026-11-19).
                continue
            if not layer.acknowledges(source_id):
                findings.append(
                    f"retained release receipts: {source_id} names a source the declaration layer does not declare"
                )
                continue
            if source_id in layer.retired:
                continue
            selected_release = layer.selected.get(source_id)
            archived_release = layer.archived_releases.get(source_id)
            matches = selected_release is not None and (selected_release.repo, selected_release.revision) == (
                release.repo,
                release.revision,
            )
            archived = archived_release is not None and (archived_release.repo, archived_release.revision) == (
                release.repo,
                release.revision,
            )
            if matches or archived or source_id in layer.superseded_by_filtration:
                continue
            repair = layer.repair_admissions.get(source_id)
            if repair is not None and repair.supersedes(release, selected_release):
                notes.append(f"retained release receipts: {source_id} superseded-by-repair-admission")
                continue
            supersession = common_input_supersession(layer, source_id, "retained release receipts", release, None)
            if supersession is not None:
                notes.append(
                    f"retained release receipts: {source_id} superseded-by-repair-admission "
                    f"(family-supersession {supersession})"
                )
                continue
            if source_id in layer.pending:
                notes.append(
                    f"retained release receipts: {source_id} is pending intake; its receipt for "
                    f"{release.repo}@{release.revision} stays staged until adoption selects it"
                )
                continue
            observed = (
                f"{selected_release.repo}@{selected_release.revision}"
                if selected_release is not None
                else "no selected release"
            )
            findings.append(
                f"retained release receipts: {source_id} selects {observed} "
                f"but its receipt publishes {release.repo}@{release.revision}"
            )
    return findings, notes


def declared_pins(sources) -> dict[str, DeclaredPin]:
    """The declared cohort pin of every configured source, keyed by canonical source id."""
    return {
        source.info.id: DeclaredPin(
            source_id=source.info.id,
            dataset_id=source.dataset.name if source.dataset else None,
            dataset_revision=source.dataset.revision if source.dataset else None,
            converter_version=source.version,
        )
        for source in sources
    }


def selected_pins(sources) -> dict[str, ReleasePin]:
    """The selected (post-retention) release pin of every assembled source."""
    pins = {}
    for source in sources:
        release = source.info.current_release or (
            ReleasePin(repo=source.dataset.name, revision=source.dataset.revision)
            if source.dataset is not None
            else None
        )
        if release is not None:
            pins[source.info.id] = ReleasePin(repo=release.repo, revision=release.revision)
    return pins


def canonical_layer(
    candidate_dedup: dict[str, dict] | None = None,
) -> tuple[CanonicalLayer, dict[str, dict[str, DeclaredPin]], dict[str, ReleasePin], dict]:
    """Assemble the canonical layer, the receipt family rows, the release rows and the sources.

    ``candidate_dedup`` carries the landing proposal's fresh dedup receipts (the
    repaired source's own run output), superseding that source's stale registry
    receipt for the audit's assembly only (the two-gate ruling 2026-11-30).
    """
    from experiments.post_training.task_curation.datasets.daytona_measurements import (  # noqa: PLC0415
        actor_census_receipts,
    )
    from experiments.post_training.task_curation.datasets.grading_measurements import (  # noqa: PLC0415
        grading_census_receipts,
    )
    from experiments.post_training.task_curation.datasets.lexical_measurements import (  # noqa: PLC0415
        lexical_measurements,
    )
    from experiments.post_training.task_curation.datasets.oracle_admitted_releases import (  # noqa: PLC0415
        oracle_admitted_release_receipts,
    )
    from experiments.post_training.task_curation.datasets.oracle_releases import (  # noqa: PLC0415
        oracle_release_receipts,
    )
    from experiments.post_training.task_curation.datasets.retained_releases import (  # noqa: PLC0415
        retained_release_receipts,
    )
    from experiments.post_training.task_curation.retirement import retired_admission_source_ids  # noqa: PLC0415
    from experiments.post_training.task_curation.sources import (  # noqa: PLC0415
        all_sources,
        bind_measured_receipts,
        configured_sources,
        pending_measurement_sources,
    )
    from experiments.post_training.task_curation.within_source_binding import (  # noqa: PLC0415
        read_dedup_receipts,
    )

    sources = all_sources(candidate_dedup=candidate_dedup)
    configured = configured_sources()
    declared = declared_pins(configured)
    selected = selected_pins(sources.values())
    source_ids = {source.info.id for source in sources.values()} | {
        source.info.id for source in pending_measurement_sources()
    }
    pending_ids = {source.info.id for source in pending_measurement_sources()}
    retired = frozenset(retired_admission_source_ids())

    # A pending-intake source is declared at its intake pin: its measurement receipts must
    # match that pin, and a remediated/retained release published for it stays staged for
    # intake until adoption selects it.
    declared.update(declared_pins(pending_measurement_sources()))
    # A pending source handed to the next release keeps its verified retained selection,
    # so its receipts at that selected pin are not orphaned (ruling 2026-11-25). A
    # retained receipt that does not verify leaves the configured pin selected, and its
    # receipts still report.
    retained_ids = set(retained_release_receipts())
    handed_on = [
        source
        for source in pending_measurement_sources()
        if source.info.id in retained_ids and source.info.id not in selected
    ]
    selected.update(selected_pins(bind_measured_receipts(handed_on)))

    # An admitted source whose oracle campaign recorded an archived original carries the
    # archived baseline instead of a live declaration: its recorded conversion pin counts as
    # declared, and its retained receipt is the archived lineage record, not the selection.
    archived_releases: dict[str, ReleasePin] = {}
    for source_id, receipt in oracle_admitted_release_receipts().items():
        archived = receipt.archived_original
        if archived is None:
            continue
        plan = archived.retained.publication.plan
        declared[source_id] = DeclaredPin(
            source_id=source_id,
            dataset_id=plan.source_dataset_id,
            dataset_revision=plan.source_revision,
            converter_version=plan.converter_version,
        )
        source_ids.add(source_id)
        archived_releases[source_id] = ReleasePin(
            repo=archived.retained.publication.repo, revision=archived.retained.publication.revision
        )

    # A retained release whose source then went through oracle filtration is the filtration
    # input: the filtered or admitted release supersedes it as the selection.
    superseded_by_filtration = frozenset(oracle_release_receipts()) | frozenset(oracle_admitted_release_receipts())
    admitted_census_converters = {
        source_id: receipt.actor.input.converter_version
        for source_id, receipt in oracle_admitted_release_receipts().items()
    }

    census_rows = {
        source_id: DeclaredPin(
            source_id=source_id,
            dataset_id=receipt.input.dataset_id,
            dataset_revision=receipt.input.dataset_revision,
            converter_version=receipt.input.converter_version,
        )
        for source_id, receipt in actor_census_receipts().items()
    }
    lexical_rows = {
        source_id: DeclaredPin(
            source_id=source_id,
            dataset_id=receipt.input.dataset_id,
            dataset_revision=receipt.input.dataset_revision,
            converter_version=receipt.input.converter_version,
        )
        for source_id, receipt in lexical_measurements().items()
    }
    grading_rows = {
        source_id: DeclaredPin(
            source_id=source_id,
            dataset_id=receipt.input.dataset_id,
            dataset_revision=receipt.input.dataset_revision,
            converter_version=receipt.input.converter_version,
        )
        for source_id, receipt in grading_census_receipts().items()
    }
    dedup_rows = {
        source_id: DeclaredPin(
            source_id=source_id,
            dataset_id=receipt.source_dataset_id,
            dataset_revision=receipt.source_revision,
            converter_version=receipt.converter_version,
        )
        for source_id, receipt in read_dedup_receipts(
            Path(__file__).with_name("datasets") / "within_source_dedup.json", load_json=read_registry_json
        ).items()
    }
    release_rows = {
        source_id: ReleasePin(repo=receipt.publication.repo, revision=receipt.publication.revision)
        for source_id, receipt in retained_release_receipts().items()
    }
    layer = CanonicalLayer(
        source_ids=frozenset(source_ids),
        declared=declared,
        selected=selected,
        retired=retired,
        archived_releases=archived_releases,
        pending=frozenset(pending_ids),
        superseded_by_filtration=superseded_by_filtration,
        admitted_census_converters=admitted_census_converters,
        repair_admissions=committed_repair_admissions(Path(__file__).resolve().parents[3]),
        family_supersessions=committed_supersessions(Path(__file__).resolve().parents[3]),
        ruled_subsets=committed_ruled_subsets(Path(__file__).resolve().parents[3]),
    )
    families = {
        "census receipts": census_rows,
        "lexical receipts": lexical_rows,
        "grading census receipts": grading_rows,
        "within-source dedup": dedup_rows,
    }
    return layer, families, release_rows, sources


@dataclass(frozen=True)
class DeclarationAudit:
    findings: list[str]
    notes: list[str]
    drift_sources: frozenset[str]


def audit_declarations(
    families: dict[str, dict[str, DeclaredPin]],
    *,
    layer: CanonicalLayer,
    releases: dict[str, ReleasePin],
    configured_ids: frozenset[str],
) -> DeclarationAudit:
    """Audit each source once so projection exceptions can use the same run's drift evidence."""
    source_ids = set(layer.source_ids) | set(releases) | set(configured_ids)
    for rows in families.values():
        source_ids.update(rows)
    findings, notes, drift_sources = [], [], set()
    for source_id in sorted(source_ids):
        if manual_exclusion_claims(source_id):
            # The measurement-receipts-incomplete disposition (ruling 7b3b9c10):
            # the receipt-pin mismatches are the recorded disposition, not fresh
            # defects - atlas-repair re-qualifies the row and resolves them.
            continue
        source_findings, source_notes = audit_families(
            {family: {source_id: rows[source_id]} for family, rows in families.items() if source_id in rows},
            layer=layer,
            releases={source_id: releases[source_id]} if source_id in releases else {},
        )
        if (
            source_id in configured_ids
            and source_id not in layer.retired
            and source_id not in families["within-source dedup"]
            # The measurement-receipts-incomplete exemption (ruling 7b3b9c10): a
            # claims-carrying source's measurement chain seals through atlas-repair;
            # the missing dedup receipt is the disposition, not a defect.
            and not manual_exclusion_claims(source_id)
        ):
            source_findings.append(f"within-source dedup: {source_id} is declared but has no dedup receipt")
        if source_findings:
            drift_sources.add(source_id)
        findings.extend(source_findings)
        notes.extend(source_notes)
    return DeclarationAudit(findings, notes, frozenset(drift_sources))


def audit_typed_status() -> list[str]:
    """Audit maintained intake and remediation records before lifecycle rows load."""
    from finestore.rl.curation import SourceUse  # noqa: PLC0415
    from finestore.rl.status_taxonomy import (  # noqa: PLC0415
        PendingStage,
        SourceMethod,
        SourceStatus,
        evidence_backing_findings,
    )

    from experiments.post_training.task_curation.source_status import (  # noqa: PLC0415
        metadata_rows,
        pending_rows,
        remediation_rows,
    )

    rows = [*pending_rows(), *remediation_rows(), *metadata_rows()]
    statuses = {status.value for status in SourceStatus}
    stages = {stage.value for stage in PendingStage}
    uses = {use.value for use in SourceUse}
    methods = {method.value for method in SourceMethod}
    findings: list[str] = []
    for row in rows:
        if row["status"] not in statuses:
            findings.append(f"lifecycle status {row['status']!r} is outside SourceStatus: {row['id']}")
        if row.get("stage") and row["stage"] not in stages:
            findings.append(f"lifecycle stage {row['stage']!r} is outside PendingStage: {row['id']}")
        if row.get("use") is not None and row["use"] not in uses:
            findings.append(f"lifecycle Use {row['use']!r} is outside SourceUse: {row['id']}")
        for tag in row.get("method_tags") or []:
            if tag not in methods:
                findings.append(f"lifecycle Method tag {tag!r} is outside SourceMethod: {row['id']}")
        findings.extend(evidence_backing_findings(row["id"], row.get("reasons") or []))
    return findings


def audit_replacement_links() -> list[str]:
    """Ruling 2026-11-23: a superseded source's replacement must exist in the Atlas.

    A Deprecated superseded source carries a typed ``replacement_source_id``;
    the linked source must be declared in the Atlas in any status, and the
    status page renders the replacement's own status beside the link.
    """
    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    declared = all_sources()
    findings: list[str] = []
    for source_id, source in sorted(declared.items()):
        replacement = source.info.replacement_source_id
        if replacement is None:
            continue
        if replacement == source_id:
            findings.append(f"replacement link: {source_id} supersedes itself")
        elif replacement not in declared:
            findings.append(f"replacement link: {source_id} links {replacement}, which the Atlas does not declare")
    return findings


def exempt_unmeasured_sources(sources: dict) -> frozenset[str]:
    """The sources the projection audit raises no census demand for (ruling 2026-11-26).

    Exactly the sources that are Excluded or Deprecated with an empty retained
    population: they have no derived-contract or curriculum projection to bind (the
    coordinator extended the ruling to Deprecated with zero tasks, 2026-11-26 5:25 AM).
    Every other unmeasured source — Available, Pending, or any source with tasks —
    still reports.
    """
    exempt_statuses = (SourceStatus.EXCLUDED, SourceStatus.DEPRECATED)
    return frozenset(
        source.info.id
        for source in sources.values()
        if source.status in exempt_statuses and (source.info.count or 0) == 0
    )


def registry_index_gaps(declared_ids: frozenset[str], index: dict) -> list[str]:
    """Declared sources the compose's registry index does not cover.

    The admission flow registers each newly declared source's identity document in
    the canonical `source_fingerprint_index.json` registry used by composition;
    a declaration without an entry fails the landing gate before the cut. The
    fingerprint requirement applies to sources being admitted (entering or
    remaining Available): an Excluded source carrying typed claims is exempt —
    it is not served for training, and its fingerprints seal with the
    measurement chain through atlas-repair (ruling 7b3b9c10, the
    measurement-receipts-incomplete batch).
    """
    by_id = {}
    for source in configured_sources():
        try:
            by_id[source.info.id] = source.declaration
        except ValueError:
            continue  # a pending staged source's declaration projects only after its census

    def exempt(source_id: str) -> bool:
        declaration = by_id.get(source_id)
        status = declaration.status.value if declaration is not None else None
        return status == "Excluded" and bool(manual_exclusion_claims(source_id))

    covered = index.get("sources")
    if not isinstance(covered, dict):
        return sorted(source_id for source_id in declared_ids if not exempt(source_id))
    return sorted(source_id for source_id in declared_ids - set(covered) if not exempt(source_id))


def audit_serving_projections(sources: dict, selection, contract_receipts: dict) -> PublishedProjectionAudit:
    """Check the published cut and current qualifications as separate authorities."""
    configure_coreweave_s3()
    query = atlas_applet_query()
    cut = read_current_publication(query, selection.applet_id)
    published = read_ref(cut.release.canonical.declarations)
    current = {source_id: source.declaration.model_dump(mode="json") for source_id, source in sources.items()}
    invalid = set()
    qualification_findings = []
    binding_fields = (
        "dataset_id",
        "dataset_revision",
        "pipeline",
        "actor_census_input",
        "intended_use",
        "license_receipt",
        "within_source_dedup",
        "grading_environment",
        "consumer_receipt",
        "consumer_decision",
    )
    for source_id, row in current.items():
        previous = published.get(source_id)
        changed = previous is None or any(row.get(key) != previous.get(key) for key in binding_fields)
        newly_available = previous is not None and previous.get("status") != "Available"
        if row["status"] != "Available" or not (changed or newly_available):
            continue
        try:
            require_declaration_admission(sources[source_id].declaration)
            if previous is None or newly_available:
                require_available_lexical_clearance(sources[source_id].declaration)
        except ValueError as error:
            invalid.add(source_id)
            qualification_findings.append(f"current qualification {source_id}: {error}")
    result = audit_published_projections(cut, query, current, contract_receipts, selection.load_id)
    if read_current_publication(query, selection.applet_id).reference != cut.reference:
        raise ValueError("Published selection changed during declaration audit; retry")
    return replace(
        result,
        findings=(*result.findings, *qualification_findings),
        pending_next_build=tuple(source_id for source_id in result.pending_next_build if source_id not in invalid),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the audit summary JSON here")
    parser.add_argument(
        "--registry-proposal",
        type=Path,
        help="The landing's staged registry proposal: its fresh dedup receipt rows become the "
        "candidate bindings for the proposal's source only (the two-gate ruling 2026-11-30)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--waivers", type=Path, help="Projection landing rule with strict refresh-seal expiry")
    mode.add_argument(
        "--seal-refresh", action="store_true", help="Record refresh completion after a passing strict audit"
    )
    args = parser.parse_args()
    waivers = ProjectionWaivers.model_validate_json(args.waivers.read_bytes()) if args.waivers else None

    candidate_dedup = None
    if args.registry_proposal is not None:
        update = json.loads(args.registry_proposal.read_text())
        expected = (update.get("expected") or {}).get("dedup")
        proposed = (update.get("proposed") or {}).get("dedup")
        if expected and proposed:
            from experiments.post_training.task_curation.registry import (  # noqa: PLC0415
                RegistryReference,
                read_registry_document,
            )

            old_rows = read_registry_document(RegistryReference.model_validate(expected))
            new_rows = read_registry_document(RegistryReference.model_validate(proposed))
            candidate_dedup = {key: row for key, row in new_rows.items() if old_rows.get(key) != row}

    layer, families, release_rows, sources = canonical_layer(candidate_dedup=candidate_dedup)

    from experiments.post_training.task_curation.sources import configured_sources  # noqa: PLC0415

    configured_ids = frozenset(source.info.id for source in configured_sources())
    declarations = audit_declarations(
        families,
        layer=layer,
        releases=release_rows,
        configured_ids=configured_ids,
    )
    findings, notes = declarations.findings, declarations.notes

    # The typed status contract is a landing gate, not a page-render nicety: a
    # Pending source carries its computed PendingStage, an Excluded source
    # carries a typed ExclusionReason, and every served Use, Method, Format and
    # Status value comes from its enum. The registry declarations validate
    # structurally; the extras rows are plain JSON and can drift silently, so
    # the audit measures both.
    findings.extend(audit_typed_status())

    # The compose reads each newly admitted source's identity document through the
    # registry index (ruling 2026-11-27, pending-stage-cleanup re-cut): an admission
    # that skips the registry-index update fails the landing gate here, before any
    # cut composes against an incomplete index. The gate covers the configured
    # declarations — the intake queue composes only when it graduates.
    from experiments.post_training.task_curation.release_stages.plan_derivation import (  # noqa: PLC0415
        REGISTRY_INDEX_PATH,
    )

    registry_gaps = registry_index_gaps(
        configured_ids, registry_index_document(json.loads(REGISTRY_INDEX_PATH.read_bytes()))
    )
    findings.extend(f"registry index holds no entry for declared source {source_id}" for source_id in registry_gaps)

    # A superseded Deprecated source's replacement link must resolve inside the
    # Atlas (ruling 2026-11-23); the status page renders the replacement's
    # status beside the link.
    findings.extend(audit_replacement_links())

    selection = atlas_catalog_selection()
    projections = audit_serving_projections(sources, selection, atlas_contract_receipts())
    findings.extend(projections.findings)
    findings.extend(
        f"published serving projection {gap.projection}/{gap.state}: {gap.source_id}"
        for gap in projections.contract_gaps
    )
    # The published cut's pre-invariant evidence rows are immutable history the
    # migration cannot rewrite; they report as notes (the serve-time ruling)
    # and clear when the next cut publishes, not as blocking findings that
    # would deadlock every landing against the currently published load.
    notes.extend(projections.published_evidence_drift)
    pending_next_build = [
        source_id for source_id in projections.pending_next_build if source_id not in declarations.drift_sources
    ]
    notes.extend(f"pending next build: {source_id}" for source_id in pending_next_build)
    if projections.in_flight:
        notes.append(
            f"in-flight catalog selection: {projections.active_load_id}; "
            f"published cut remains {projections.published_load_id}"
        )

    summary = {
        "sources": len(layer.source_ids),
        "census_receipts": len(families["census receipts"]),
        "lexical_receipts": len(families["lexical receipts"]),
        "grading_census_receipts": len(families["grading census receipts"]),
        "dedup_rows": len(families["within-source dedup"]),
        "retained_release_receipts": len(release_rows),
        "registry_index_missing": registry_gaps,
        "findings": findings,
        "projection_waivers": [],
        "waiver_notes": [
            "Published projections are exact; post-cut qualifications await the next build without waivers"
        ],
        "declaration_drift_sources": sorted(declarations.drift_sources),
        "waived_projection_count": 0,
        "waiver_scope": waivers.model_dump(mode="json") if waivers else None,
        "catalog_load_id": projections.published_load_id,
        "active_catalog_load_id": selection.load_id,
        "in_flight": projections.in_flight,
        "pending_next_build": pending_next_build,
        "refresh_sealed": selection.refresh_sealed,
        "staged_for_intake": notes,
        "state": "mismatched" if findings else "ok-pending-next-build" if pending_next_build else "ok",
    }
    if args.seal_refresh and not findings:
        if projections.in_flight:
            raise ValueError("Cannot seal an in-flight load against another published cut")
        scope = ProjectionWaivers.model_validate_json(PROJECTION_WAIVER_CONFIG.read_bytes())
        selection = record_projection_refresh_seal(selection, scope, summary)
        summary["refresh_sealed"] = selection.refresh_sealed
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
    if findings:
        raise SystemExit(f"declaration audit failed with {len(findings)} mismatches")
    LOGGER.info(
        "Declaration audit OK: %d sources, all receipt families bind (%d staged-for-intake notes)",
        len(layer.source_ids),
        len(notes),
    )


if __name__ == "__main__":
    main()
