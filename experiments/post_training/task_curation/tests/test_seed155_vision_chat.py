# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_vision_chat
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources


def test_vision_chat_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_vision_chat.sources()
    assert len(sources) == 5
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        assert isinstance(cohort, PrebuiltCohort)
        assert cohort.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
        assert cohort.expected_rows > 0
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
        assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3, LicenseCheckRule.CUSTOM: 1, LicenseCheckRule.MISSING: 1})
