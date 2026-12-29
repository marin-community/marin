# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned license receipts stay bound to the pin each declaration names."""

import re

import pytest
from finestore.rl.licenses import LicenseCheckVerdict, check_license, require_license

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.models import RLSource, UpstreamHost
from experiments.post_training.task_curation.datasets.license_receipts import PINNED_LICENSE_RECEIPTS
from experiments.post_training.task_curation.sources import all_sources

# A commit a tarball or payload URL names; archive upstreams pin their own digest beside it.
COMMIT_IN_URL = re.compile(r"/([0-9a-f]{40})(?:/|$)")


@pytest.fixture(scope="module")
def specs() -> dict[str, RLSource]:
    declared = all_sources()
    return {
        source_id: convert_rl_data_source(declared[source_id], spec_commit_sha="HEAD")
        for source_id in PINNED_LICENSE_RECEIPTS
    }


def _pins_the_declaration_names(spec: RLSource, receipt) -> set[str]:
    """Every immutable reference the receipt's evidence may have been read at."""
    pins = {spec.upstream.revision}
    if spec.upstream.host in (UpstreamHost.URL, UpstreamHost.GITHUB):
        pins |= set(COMMIT_IN_URL.findall(spec.upstream.repo))
    if spec.upstream.host is UpstreamHost.URL:
        # An archive upstream pins its own digest, so the document is read at the address that
        # serving digest identifies rather than at a revision the URL names.
        pins.add(spec.upstream.repo)
    if receipt.resolved_source is not None:
        pins.add(receipt.resolved_source.revision)
    if receipt.lineage is not None:
        pins.add(receipt.lineage.revision)
    return pins


def test_every_pinned_receipt_matches_the_declaration_that_uses_it(specs):
    """A re-pinned source needs a receipt resolved at its new pin, not a rebinding of the old one."""
    for source_id, receipt in PINNED_LICENSE_RECEIPTS.items():
        spec = specs[source_id]
        assert (receipt.source_id, receipt.dataset_id, receipt.revision) == (
            source_id,
            spec.upstream.repo,
            spec.upstream.revision,
        )


# A ref that moves: evidence read from one of these is not reproducible.
MUTABLE_REF = re.compile(r"/(HEAD|main|master|latest)(?:/|$)")


def test_pinned_receipts_carry_evidence_fetched_at_the_declared_pin(specs):
    """Every receipt cites a document at a pin it names, and no evidence is read from a mutable ref."""
    assert PINNED_LICENSE_RECEIPTS
    for source_id, receipt in PINNED_LICENSE_RECEIPTS.items():
        pins = _pins_the_declaration_names(specs[source_id], receipt)
        assert receipt.evidence, source_id
        for item in receipt.evidence:
            assert not MUTABLE_REF.search(item.url), (source_id, item.url)
        assert any(any(pin in item.url for pin in pins) for item in receipt.evidence), (source_id, sorted(pins))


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
