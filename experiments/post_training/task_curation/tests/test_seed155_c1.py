# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_c1
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_c1_sources_import_pinned_releases_with_permissive_license_receipts():
    declared = all_sources()
    sources = seed155_c1.sources()
    assert len(sources) == 4
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        assert cohort.repo.startswith("open-athena/seed155-")
        assert cohort.expected_rows > 0
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
        assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 4})


def test_c1_sources_are_runnable():
    runnable = runnable_sources()
    for source in seed155_c1.sources():
        assert source.name in runnable
