# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The license receipt reproduction comparison and verdict."""

from finestore.rl.licenses import LicenseReceipt, LicenseSourcePin

from experiments.post_training.task_curation import license_reproduction
from experiments.post_training.task_curation.license_resolution import license_evidence
from experiments.post_training.task_curation.tests.license_publication_fixtures import (
    DATASET,
    LICENSE_RESOLVER_VERSION,
    PREFIX,
    REVISION,
)


def _receipt_document(evidence_count: int) -> dict:
    receipt = LicenseReceipt(
        source_id="fixture:source",
        dataset_id=DATASET,
        revision=REVISION,
        resolved_at="2026-11-15T00:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            license_evidence(f"{PREFIX}doc{index}", f"License: MIT, document {index}.\n".encode(), "dataset_card")
            for index in range(evidence_count)
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
        resolved_source=LicenseSourcePin(
            dataset_id=DATASET,
            revision=REVISION,
            url=PREFIX,
            declaration=license_evidence(f"{PREFIX}declaration", b"declared upstream\n", "wrapper_source"),
        ),
    )
    return receipt.model_dump(mode="json")


def test_reproduction_holds_for_the_same_inventory():
    sealed = _receipt_document(3)
    comparison = license_reproduction.compare(_receipt_document(3), sealed)
    assert license_reproduction.reproduction_verdict(comparison) is True
    assert comparison["evidence_count"] == {"produced": 3, "sealed": 3}


def test_reproduction_requires_equal_evidence_counts():
    """A changed evidence inventory is not a reproduction even with zero per-entry mismatches.

    The per-evidence comparison runs to the shorter list, so a dropped trailing
    document leaves no mismatch and only the count exposes the change.
    """
    sealed = _receipt_document(3)
    comparison = license_reproduction.compare(_receipt_document(2), sealed)
    assert comparison["evidence_count"] == {"produced": 2, "sealed": 3}
    assert comparison["per_evidence_mismatch_count"] == 0
    assert license_reproduction.reproduction_verdict(comparison) is False


def test_reproduction_requires_the_resolved_pins():
    sealed = _receipt_document(3)
    produced = _receipt_document(3)
    produced["revision"] = "b" * 40
    comparison = license_reproduction.compare(produced, sealed)
    assert license_reproduction.reproduction_verdict(comparison) is False
