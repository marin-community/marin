# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_ready_pins
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_ready_pin_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_ready_pins.sources()
    expected_rows = {
        "LiberCoders:CLI-Gym": 1655,
        "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1": 90307,
        "ProgramGym:programgym-1648": 8,
    }
    assert {source.info.id for source in sources} == set(expected_rows)
    assert {source.info.id: source.config.expected_rows for source in sources} == expected_rows
    runnable = runnable_sources()
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        assert source.name in runnable
        assert runnable[source.name].info.id == source.info.id
        cohort = source.config
        assert isinstance(cohort, PrebuiltCohort)
        assert cohort.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
        assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3})
