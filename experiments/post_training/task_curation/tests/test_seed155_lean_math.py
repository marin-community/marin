# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_lean_math
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources

PROOFNET_FUZZED_TASKS = 69
"""Tasks the pinned ProofNet fuzzed release publishes, before the two compile-verified defects."""


def test_lean_math_sources_bind_pinned_full_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_lean_math.sources()
    assert len(sources) == 7
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        dataset = source.dataset
        assert isinstance(cohort, PrebuiltCohort)
        assert dataset is not None
        assert cohort.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
        assert cohort.expected_rows > 0
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
        assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 7})


def test_proofnet_fuzzed_publishes_only_the_tasks_whose_reference_compiles():
    source = next(
        source for source in seed155_lean_math.sources() if source.info.id == "marcusm117:ProofNet-Verified@fuzzed"
    )
    cohort = source.config
    assert cohort.expected_rows == 67
    assert cohort.defect_keys == frozenset(
        {"marcusm117_proofnet_verified_fuzzed:00047", "marcusm117_proofnet_verified_fuzzed:00049"}
    )
    assert "2 compile-verified source defects dropped" in source.info.notes
    for key in cohort.defect_keys:
        assert key in source.info.notes
