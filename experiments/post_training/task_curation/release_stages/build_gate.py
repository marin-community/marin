# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Uncached Atlas ownership and admission checks before any build work."""

import argparse
import hashlib
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from finestore.rl.status_taxonomy import ExclusionEvidence, ExclusionEvidenceKind
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.release_stages import alerts
from experiments.post_training.task_curation.release_stages.atlas_drift import (
    CheckState,
    DriftCheck,
    DriftEvidence,
    DriftReport,
    measure_drift,
)
from experiments.post_training.task_curation.release_stages.build_warnings import PendingWarning, pending_warnings
from experiments.post_training.task_curation.release_stages.drift_bindings import derive_drift_bindings
from experiments.post_training.task_curation.release_stages.frozen_build import (
    BuildExecutionScope,
    measure_frozen,
    validate_scope,
)
from experiments.post_training.task_curation.release_stages.guard import attested_revision, repo_head
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.source_owners import PENDING_ADMISSION_OWNER
from experiments.post_training.task_curation.source_status import pending_rows
from experiments.post_training.task_curation.sources import all_sources

BUILD_EVIDENCE_URI_ENV = "ATLAS_BUILD_EVIDENCE_URI"
BUILD_EVIDENCE_SHA256_ENV = "ATLAS_BUILD_EVIDENCE_SHA256"


def regional_attempt_ref() -> ArtifactRef | None:
    """Resolve the root submitter's native receipt wiring at the build boundary."""
    uri, digest = os.environ.get(BUILD_EVIDENCE_URI_ENV), os.environ.get(BUILD_EVIDENCE_SHA256_ENV)
    return ArtifactRef(uri=uri, sha256=digest) if uri and digest else None


def check_build(
    sources: dict[str, RlDataSource], evidence_ref: ArtifactRef | None, repo_root: Path, *, release_id: str = ""
) -> DriftReport:
    """Measure the CURRENT build tree on every invocation, without writing anything."""
    declared = {source.info.id: source.declaration.model_dump(mode="json") for source in sources.values()}
    attested = attested_revision()
    if attested is not None:
        attempt = regional_attempt_ref()
        document = read_ref(attempt) if attempt is not None else None
        evidence = (
            DriftEvidence.model_validate(document["drift"]["current_evidence"])
            if document is not None
            and document["kind"] == "atlas-build-admission-v1"
            and document["release_id"] == release_id
            and not document["blocked"]
            else None
        )
        if evidence is None or evidence.current_revision != attested or not evidence.current_tree_sha:
            admitted = tuple(sorted(source_id for source_id, row in declared.items() if row["status"] == "Available"))
            return DriftReport(
                admitted_source_ids=admitted,
                checks=tuple(
                    DriftCheck(
                        source_id=source_id,
                        check="current-build-evidence",
                        state=CheckState.UNAVAILABLE,
                        evidence=ExclusionEvidence(
                            kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                            message="Regional build requires sealed drift evidence for its exact attested CURRENT tree",
                            expected="build-admission-receipt",
                        ),
                    )
                    for source_id in admitted
                ),
            )
        # The regional source bundle has no git database. Its landed attestation
        # binds CURRENT; every source is checked again against the pinned facts.
        # The workstation submit path independently re-derives these bindings.
        return measure_drift(declared, evidence).model_copy(
            update={"current_evidence": evidence.model_dump(mode="json")}
        )
    qualification_ref = (
        DriftEvidence.model_validate(read_ref(evidence_ref)).qualification_index if evidence_ref else None
    )
    evidence = derive_drift_bindings(sources, repo_root, census_ref=evidence_ref, qualification_ref=qualification_ref)
    return measure_drift(declared, evidence).model_copy(update={"current_evidence": evidence.model_dump(mode="json")})


def build_gate(
    release_id: str,
    evidence: ArtifactRef | None,
    repo_root: Path,
    *,
    receipt_root: str | None,
    scope: BuildExecutionScope | None = None,
) -> DriftReport:
    """Warn and check before graph/cache selection; seal each write-mode attempt."""
    if scope is not None and scope.data_revision != repo_head(repo_root):
        return frozen_build_gate(
            release_id,
            evidence,
            repo_root,
            receipt_root=receipt_root,
            scope=scope,
            current_attempt=regional_attempt_ref() if attested_revision() else None,
        )
    sources = all_sources()
    warnings = pending_warnings(sources, pending_rows())
    for warning in warnings:
        print(f"WARNING Pending {warning.source_id} owner={warning.owner}: {warning.question}")
    report = check_build(sources, evidence, repo_root, release_id=release_id)
    excluded = {check.source_id for check in report.checks if check.state is CheckState.DRIFT}
    warned = {warning.source_id for warning in warnings}
    newly_pending = tuple(
        PendingWarning(source_id, PENDING_ADMISSION_OWNER.owner)
        for source_id in sorted(set(report.pending) - excluded - warned)
    )
    for warning in newly_pending:
        print(f"WARNING Pending {warning.source_id} owner={warning.owner}: {warning.question}")
    warnings = (*warnings, *newly_pending)
    document = {
        "kind": "atlas-build-admission-v1",
        "release_id": release_id,
        "checked_at": datetime.now(UTC).isoformat(),
        "pending": [warning.__dict__ for warning in warnings],
        "drift": report.model_dump(mode="json"),
        "blocked": report.blocked,
    }
    return seal_attempt(document, report, receipt_root)


def frozen_build_gate(
    release_id: str,
    evidence: ArtifactRef | None,
    repo_root: Path,
    *,
    receipt_root: str | None,
    scope: BuildExecutionScope,
    current_attempt: ArtifactRef | None,
) -> DriftReport:
    producer = repo_head(repo_root)
    if attested_revision() is None:
        document = measure_frozen(scope, release_id, evidence, repo_root)
    else:
        if current_attempt is None:
            raise ValueError("Regional continuation requires its sealed frozen admission scope")
        document = read_ref(current_attempt)
    if document["kind"] != "atlas-build-admission-v1" or document["release_id"] != release_id:
        raise ValueError("Frozen admission attempt belongs to another release")
    report = validate_scope(document, scope, producer)
    for warning in document["pending"]:
        print(f"WARNING Pending {warning['source_id']} owner={warning['owner']}: {warning['question']}")
    document = {
        **document,
        "checked_at": datetime.now(UTC).isoformat(),
        "drift": report.model_dump(mode="json"),
        "blocked": report.blocked,
    }
    return seal_attempt(document, report, receipt_root)


def seal_attempt(document: dict, report: DriftReport, receipt_root: str | None) -> DriftReport:
    release_id = document["release_id"]
    if receipt_root is not None:
        raw = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
        path = StoragePath(f"{receipt_root}/build-attempts/{uuid.uuid4().hex}.json")
        path.write_bytes(raw, auto_mkdir=True)
        ref = ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())
        if read_ref(ref) != document:
            raise ValueError("build receipt readback disagrees")
        emit = alerts.stage_failed if report.blocked else alerts.stage_finished
        emit(release_id, "atlas-drift", {"receipt": ref.model_dump(mode="json"), "blocked": report.blocked})
        report = report.model_copy(update={"build_receipt": ref})
    print(json.dumps(document, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    ref = ArtifactRef.model_validate_json(args.evidence.read_text()) if args.evidence else None
    report = build_gate(args.release, ref, Path(__file__).resolve().parents[4], receipt_root=None)
    return 1 if report.blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
