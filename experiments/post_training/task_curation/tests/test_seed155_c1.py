# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_c1
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

EXPECTED_ROWS = {
    "Nvidia:Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1": 20000,
    "OpenMed:Medical-Reasoning-SFT-Qwen3-Next-80B": 20000,
    "Nvidia:Nemotron-Math-Proofs-v3-RL": 9597,
    "Nvidia:When2Call": 20000,
    "wanglab:bioreason-pro-rl-reasoning-data": 9161,
    "ByteDance-Seed:DiscoX@fuzzed": 259,
    "abachaa:MEDEC@fuzzed": 28,
}
SFT_ONLY = {
    "Nvidia:Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
    "OpenMed:Medical-Reasoning-SFT-Qwen3-Next-80B",
    "Nvidia:When2Call",
}


def test_c1_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_c1.sources()
    assert {source.info.id for source in sources} == set(EXPECTED_ROWS)
    assert {source.info.id: source.config.expected_rows for source in sources} == EXPECTED_ROWS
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
        assert receipt.evidence[0].quoted_lines
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 7})


def test_sft_only_c1_sources_carry_ruling_70_tags_and_are_not_runnable():
    declared = all_sources()
    runnable = runnable_sources()
    for source_id in SFT_ONLY:
        source = declared[source_id]
        assert {"rl", "sft"} <= set(source.info.tags)
        assert EXCLUDED_TAG in source.info.tags
        assert source.declaration.status == "Excluded"
        assert source.name not in runnable
    for source in seed155_c1.sources():
        if source.info.id not in SFT_ONLY:
            assert EXCLUDED_TAG not in source.info.tags
            assert source.name in runnable
