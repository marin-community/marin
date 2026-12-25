# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_c1
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

SFT_ONLY = {
    "Nvidia:Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
    "OpenMed:Medical-Reasoning-SFT-Qwen3-Next-80B",
    "Nvidia:When2Call",
}


def test_c1_sources_import_pinned_releases_with_permissive_license_receipts():
    declared = all_sources()
    sources = seed155_c1.sources()
    assert len(sources) == 7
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
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 7})


def test_sft_only_c1_sources_carry_both_method_tags_and_stay_out_of_selection():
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
            assert source.name in runnable
