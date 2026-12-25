# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_bioreason
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_bioreason_source_imports_repaired_pin_with_permissive_receipt():
    declared = all_sources()
    sources = seed155_bioreason.sources()
    assert len(sources) == 1
    source = sources[0]
    assert declared[source.info.id].config == source.config
    assert declared[source.info.id].info.license_receipt == source.info.license_receipt
    cohort = source.config
    assert cohort.repo == seed155_bioreason.REPO
    assert cohort.revision == seed155_bioreason.REVISION
    assert cohort.expected_rows == 9161
    receipt = source.info.license_receipt
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
    assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
    assert receipt.evidence[0].sha256 == seed155_bioreason.README_SHA256
    assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    assert source.name in runnable_sources()
