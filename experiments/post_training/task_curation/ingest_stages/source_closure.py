# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Close a source with verified typed evidence in one Atlas database transaction."""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Literal

from finestore.rl.status_taxonomy import (
    ExclusionBinding,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.source_fingerprints import DuplicateLabel

from experiments.post_training.task_curation.atlas_db_models import StageReceiptRow
from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore, configured_atlas_store
from experiments.post_training.task_curation.task_neighbors import DUPLICATE_THRESHOLD


class SealedReceipt(BaseModel):
    """One sealed evidence document: the exact bytes the closure binds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uri: str
    sha256: str


class DuplicateOfSourceEvidence(BaseModel):
    """The duplicate-of-source closure's evidence: the keeper and the sealed receipt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_source_id: str = Field(min_length=1)
    receipt: SealedReceipt


class LicenseBanEvidence(BaseModel):
    """The license-ban closure's evidence: the sealed license assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment: SealedReceipt


class DeliveryContractMissingEvidence(BaseModel):
    """The delivery-contract-missing closure's evidence: the sealed census that
    measures the population's rows as carrying no verifier contract of their own."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    census: SealedReceipt


class GraderDefectEvidence(BaseModel):
    """The grader-defect closure's evidence: the sealed converter rejection receipt
    that measures the population's rows as failing conversion on a grader defect."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rejection: SealedReceipt


class SourceClosureConfig(BaseModel):
    """The reviewed config that drives one typed closure landing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(min_length=1)
    reason: Literal["duplicate-of-source", "license-ban", "delivery-contract-missing", "grader-defect"]
    ruling: str = Field(min_length=1)
    duplicate_of_source: DuplicateOfSourceEvidence | None = None
    license_ban: LicenseBanEvidence | None = None
    delivery_contract_missing: DeliveryContractMissingEvidence | None = None
    grader_defect: GraderDefectEvidence | None = None

    def receipt(self) -> SealedReceipt:
        """The closure's sealed evidence document for the configured reason."""
        if self.reason == "duplicate-of-source":
            if self.duplicate_of_source is None:
                raise ValueError("a duplicate-of-source closure config carries no duplicate_of_source evidence")
            return self.duplicate_of_source.receipt
        if self.reason == "delivery-contract-missing":
            if self.delivery_contract_missing is None:
                raise ValueError(
                    "a delivery-contract-missing closure config carries no delivery_contract_missing census"
                )
            return self.delivery_contract_missing.census
        if self.reason == "grader-defect":
            if self.grader_defect is None:
                raise ValueError("a grader-defect closure config carries no grader_defect rejection receipt")
            return self.grader_defect.rejection
        if self.license_ban is None:
            raise ValueError("a license-ban closure config carries no license_ban assessment")
        return self.license_ban.assessment

    def canonical_source_id(self) -> str | None:
        if self.reason == "duplicate-of-source":
            assert self.duplicate_of_source is not None
            return self.duplicate_of_source.canonical_source_id
        return None


def verified_receipt_bytes(receipt: SealedReceipt) -> bytes:
    """The receipt's exact bytes, failing closed on a sha256 mismatch."""
    payload = StoragePath(receipt.uri).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != receipt.sha256:
        raise ValueError(f"closure receipt sha256 mismatch: {digest} != {receipt.sha256}")
    return payload


def duplicate_counterpart_violation(receipt_bytes: bytes, source_id: str, canonical_source_id: str) -> str | None:
    """The overlap receipt's duplicate-verdict check, when the receipt has that shape.

    A census or provenance receipt carries no reviews block and binds as plain
    provenance; an overlap-shaped receipt must name the canonical keeper as the
    duplicate verdict's counterpart. A coordinator-ruled containment also
    satisfies the check: the source's content is measured into the canonical
    keeper (source→canonical at or above the duplicate threshold) without the
    reverse — a subset member of a family whose every task the keeper already
    serves. A reverse-direction-only match (canonical→source at or above the
    threshold while the source's own content measures below it) still refuses:
    that direction proves the keeper contains the source's neighborhood, not
    that the source's tasks are served.
    """
    try:
        document = json.loads(receipt_bytes)
    except json.JSONDecodeError:
        return None
    reviews = document.get("reviews")
    if not isinstance(reviews, list):
        return None
    for row in reviews:
        similarity = row.get("similarity", {})
        if {similarity.get("left"), similarity.get("right")} == {source_id, canonical_source_id}:
            if row.get("verdict", {}).get("label") == DuplicateLabel.DUPLICATE.value:
                return None
            if contained_in_canonical(row, source_id, canonical_source_id):
                return None
            return "the receipt pairs the source with its canonical keeper at a non-duplicate verdict"
    return f"the overlap receipt carries no duplicate verdict pairing {source_id} with {canonical_source_id}"


def contained_in_canonical(row: dict, source_id: str, canonical_source_id: str) -> bool:
    """One ruled containment reading of an overlap row's measured directions.

    The duplicate verdict is bidirectional by definition; the containment
    reading accepts the forward direction alone — the source's content
    measured into the canonical keeper at or above the duplicate threshold —
    because a subset's every task is served by the keeper regardless of how
    much of the keeper it accounts for. The measured fractions are exact in
    these receipts (the confidence bounds equal the point estimates), so the
    forward fraction alone decides. A reverse-direction-only match (the keeper
    into the source) does not satisfy this reading.
    """
    fraction = forward_fraction(row, source_id, canonical_source_id)
    return fraction is not None and fraction >= DUPLICATE_THRESHOLD


def forward_fraction(row: dict, source_id: str, canonical_source_id: str) -> float | None:
    """The overlap row's source→canonical measured fraction, when it pairs them.

    Directional: the pair's left/right orientation selects which measured
    direction is the source's content flowing into the canonical keeper.
    Returns None when the row pairs other sources or carries no numeric
    fraction.
    """
    similarity = row.get("similarity", {})
    measurement = row.get("measurement", {})
    left, right = similarity.get("left"), similarity.get("right")
    if (left, right) == (source_id, canonical_source_id):
        fraction = measurement.get("left_to_right", {}).get("fraction")
    elif (left, right) == (canonical_source_id, source_id):
        fraction = measurement.get("right_to_left", {}).get("fraction")
    else:
        return None
    return fraction if isinstance(fraction, (int, float)) else None


def contained_in_canonical_row(receipt_bytes: bytes, source_id: str, canonical_source_id: str) -> float | None:
    """The receipt's measured source→canonical fraction, for the claim record."""
    try:
        document = json.loads(receipt_bytes)
    except json.JSONDecodeError:
        return None
    reviews = document.get("reviews")
    if not isinstance(reviews, list):
        return None
    for row in reviews:
        if not isinstance(row, dict) or row.get("verdict", {}).get("label") == DuplicateLabel.DUPLICATE.value:
            continue
        fraction = forward_fraction(row, source_id, canonical_source_id)
        if fraction is not None and fraction >= DUPLICATE_THRESHOLD:
            return fraction
    return None


def closure_claim(config: SourceClosureConfig, receipt_bytes: bytes) -> ExclusionClaim:
    """The typed claim built from the configured reason, evidence and ruling.

    Fails closed with the source ID: a closure whose evidence does not carry
    its locating fields is a config defect, not a bare schema error.
    """
    try:
        return _closure_claim(config, receipt_bytes)
    except ValidationError as error:
        raise ValueError(f"Closure claim for {config.source_id} is not checkable evidence: {error}") from error


def _closure_claim(config: SourceClosureConfig, receipt_bytes: bytes) -> ExclusionClaim:
    if config.reason == "duplicate-of-source":
        assert config.duplicate_of_source is not None
        violation = duplicate_counterpart_violation(
            receipt_bytes, config.source_id, config.duplicate_of_source.canonical_source_id
        )
        if violation:
            raise ValueError(violation)
        containment = contained_in_canonical_row(
            receipt_bytes, config.source_id, config.duplicate_of_source.canonical_source_id
        )
        message = (
            f"Coordinator ruling: {config.ruling} The sealed receipt proves duplicate-of-source against the "
            f"canonical keeper {config.duplicate_of_source.canonical_source_id}, which stays canonical for the "
            f"shared tasks. Clears when a replacement ruling admits {config.source_id} with the pairs "
            f"acknowledged or retires {config.duplicate_of_source.canonical_source_id} in favor of {config.source_id}."
        )
        if containment is not None:
            message = (
                f"Coordinator ruling: {config.ruling} The sealed receipt proves duplicate-of-source through "
                f"one-directional containment: {config.source_id} measures into the canonical keeper "
                f"{config.duplicate_of_source.canonical_source_id} at {containment:.4f} content-nn-v4 forward "
                f"overlap (at or above the {DUPLICATE_THRESHOLD} duplicate threshold; the reverse direction "
                "measures below it — a subset whose every task the Available keeper already serves). "
                f"The keeper stays canonical for the shared tasks. Clears when a replacement ruling admits "
                f"{config.source_id} with the pairs acknowledged or retires "
                f"{config.duplicate_of_source.canonical_source_id} in favor of {config.source_id}."
            )
        return ExclusionClaim(
            reason=ExclusionReason.DUPLICATE_OF_SOURCE,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=message,
                uri=config.duplicate_of_source.receipt.uri,
                sha256=config.duplicate_of_source.receipt.sha256,
            ),
        )
    if config.reason == "delivery-contract-missing":
        assert config.delivery_contract_missing is not None
        message = (
            f"Coordinator ruling: {config.ruling} The sealed census measures the population's rows as "
            "carrying no verifier contract of their own — no gold or test patch and empty test lists on "
            "every row, so the oracle and no-op arms run on identical repo states and the oracle-1/noop-0 "
            "requirement is unsatisfiable by construction. Clears when a replacement ruling admits a "
            "republished population whose rows carry a verifier contract a receipt binds."
        )
        return ExclusionClaim(
            reason=ExclusionReason.DELIVERY_CONTRACT_MISSING,
            binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=message,
                uri=config.delivery_contract_missing.census.uri,
                sha256=config.delivery_contract_missing.census.sha256,
            ),
        )
    if config.reason == "grader-defect":
        assert config.grader_defect is not None
        message = (
            f"Coordinator ruling: {config.ruling} The sealed converter rejection receipt measures the "
            "population's rows as failing conversion on a grader defect (the grader needs its own Docker "
            "grading service, which by the 2026-11-28 FineEnvs ruling stays behind the Harbor runtime), so "
            "the population's reward is untrustworthy as an executable TaskSpec population. Clears when a "
            "replacement ruling admits a republished population whose grader converts through the maintained "
            "machinery."
        )
        return ExclusionClaim(
            reason=ExclusionReason.GRADER_DEFECT,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message=message,
                uri=config.grader_defect.rejection.uri,
                sha256=config.grader_defect.rejection.sha256,
            ),
        )
    message = (
        f"Coordinator ruling: {config.ruling} The sealed license assessment is the closure's evidence; the "
        "sealed population remains lineage and re-admission requires a shared policy ruling (the license "
        "issue the exclusion registry's messages cite)."
    )
    return ExclusionClaim(
        reason=ExclusionReason.LICENSE_BAN,
        binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.RECEIPT,
            message=message,
            uri=config.license_ban.assessment.uri,
            sha256=config.license_ban.assessment.sha256,
        ),
    )


def stage_closure(config: SourceClosureConfig, store: AtlasDbStore) -> dict:
    """Verify evidence and atomically record the closure, claim and current lifecycle."""
    receipt = config.receipt()
    receipt_bytes = verified_receipt_bytes(receipt)
    claim = closure_claim(config, receipt_bytes).model_dump(mode="json")
    with store.connection.begin_nested():
        current = store.source(config.source_id, lock=True)
        if current is None:
            raise ValueError(f"Cannot close an unknown Atlas source: {config.source_id}")
        canonical_id = config.canonical_source_id()
        if canonical_id is not None:
            keeper = store.source(canonical_id, lock=True)
            if canonical_id == config.source_id or keeper is None or keeper.status != "Available":
                raise ValueError("Duplicate closure requires a distinct Available canonical source")
        if claim in current.exclusion_claims:
            raise ValueError(f"{config.source_id} already carries the identical {config.reason} closure claim")
        store.upsert_receipt(
            StageReceiptRow(
                source_id=config.source_id,
                pin_sha256=current.pin_sha256(),
                stage="source-closure",
                impl_version="v1",
                receipt_sha256=receipt.sha256,
                receipt_uri=receipt.uri,
                passed=True,
                payload={
                    "config": config.model_dump(mode="json"),
                    "claim": claim,
                    "population_pin": {
                        "dataset_id": current.upstream_repo,
                        "dataset_revision": current.upstream_revision,
                    },
                },
            )
        )
        store.upsert_source(
            replace(
                current,
                status="Excluded",
                stage=None,
                pending_claims=[],
                exclusion_claims=[*current.exclusion_claims, claim],
                replacement_source_id=config.canonical_source_id(),
            )
        )
    return {"source_id": config.source_id, "claim": claim, "receipt_sha256": receipt.sha256}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="The reviewed SourceClosureConfig JSON")
    parser.add_argument("--dry-run", action="store_true", help="Verify and print without writing")
    return parser


def close_source_main(argv: list[str] | None = None) -> int:
    # The receipt verification fetches sealed artifacts (often s3://); the
    # compat must be configured before any fetch.
    configure_coreweave_s3()
    args = build_parser().parse_args(argv)
    config = SourceClosureConfig.model_validate_json(args.config.read_text())
    if args.dry_run:
        claim = closure_claim(config, verified_receipt_bytes(config.receipt()))
        print(json.dumps({"claim": claim.model_dump(mode="json")}, indent=2, sort_keys=True))
        return 0
    with configured_atlas_store() as store:
        staged = stage_closure(config, store)
    print(json.dumps(staged, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(close_source_main(sys.argv[1:]))
