# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned license receipts stay bound to the pin each declaration names."""

import pytest
from finestore.rl.licenses import LicenseCheckVerdict, check_license, require_license

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.models import RLSource
from experiments.post_training.task_curation.datasets.license_receipts import PINNED_LICENSE_RECEIPTS
from experiments.post_training.task_curation.sources import all_sources


@pytest.fixture(scope="module")
def specs() -> dict[str, RLSource]:
    declared = all_sources()
    return {
        source_id: convert_rl_data_source(declared[source_id], spec_commit_sha="HEAD")
        for source_id in PINNED_LICENSE_RECEIPTS
    }


def test_every_pinned_receipt_matches_the_declaration_that_uses_it(specs):
    """A re-pinned source needs a receipt resolved at its new pin, not a rebinding of the old one."""
    for source_id, receipt in PINNED_LICENSE_RECEIPTS.items():
        spec = specs[source_id]
        assert (receipt.source_id, receipt.dataset_id, receipt.revision) == (
            source_id,
            spec.upstream.repo,
            spec.upstream.revision,
        )


def test_pinned_receipts_carry_evidence_fetched_at_the_declared_pin(specs):
    """Evidence is fetched at the declared pin, or at the origin pin a wrapper receipt resolves to."""
    for source_id, receipt in PINNED_LICENSE_RECEIPTS.items():
        pins = {specs[source_id].upstream.revision}
        if receipt.resolved_source is not None:
            pins.add(receipt.resolved_source.revision)
        huggingface = [item for item in receipt.evidence if item.url.startswith("https://huggingface.co/")]
        assert huggingface, source_id
        assert all(any(pin in item.url for pin in pins) for item in huggingface), source_id


def test_pinned_receipts_permit_the_declared_use(specs):
    for source_id, receipt in PINNED_LICENSE_RECEIPTS.items():
        spec = specs[source_id]
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS, source_id
        require_license(
            receipt,
            source_id,
            spec.upstream.repo,
            spec.upstream.revision,
            spec.intended_use,
            ban=None,
        )


def test_every_pinned_receipt_binds_to_its_declaration_without_a_family_edit(specs):
    """`all_sources` binds each pinned receipt to its declaration, so a new family needs only a receipt."""
    declared = all_sources()
    for source_id in PINNED_LICENSE_RECEIPTS:
        assert declared[source_id].info.license_receipt == PINNED_LICENSE_RECEIPTS[source_id], source_id
