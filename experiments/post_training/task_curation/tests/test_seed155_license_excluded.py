# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_license_excluded
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

EXPECTED_EXCLUSIONS = {
    "ricdomolm:deepseek-synthetic": LicenseCheckRule.RESTRICTED,
    "Alibaba-NLP:Open-DeepResearch": LicenseCheckRule.RESTRICTED,
    "cyberagent:AdTEC": LicenseCheckRule.RESTRICTED,
    "facebook:AdvancedIF": LicenseCheckRule.RESTRICTED,
    "OpenStellarTeam:Chinese-SimpleQA": LicenseCheckRule.RESTRICTED,
    "artillerywu:DeepResearch-9K": LicenseCheckRule.MISSING,
    "ricdomolm:caselawqa-8k": LicenseCheckRule.MISSING,
}


def test_license_excluded_sources_pin_readme_sha256s_and_license_receipts():
    declared = all_sources()
    sources = seed155_license_excluded.sources()
    assert len(sources) == len(EXPECTED_EXCLUSIONS)
    assert {source.info.id for source in sources} == set(EXPECTED_EXCLUSIONS)
    rules = Counter()
    for source in sources:
        assert source.info.id in declared
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        dataset = source.dataset
        assert dataset is not None
        assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision or "")
        assert dataset.url == (
            f"https://huggingface.co/datasets/{dataset.name}/tree/{dataset.revision}"
        )
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        evidence = receipt.evidence[0]
        assert evidence.url == (
            f"https://huggingface.co/datasets/{dataset.name}/blob/{dataset.revision}/README.md"
        )
        assert re.fullmatch(r"[0-9a-f]{64}", evidence.sha256)
        assert evidence.quoted_lines
        check = check_license(receipt)
        assert check.rule_id is EXPECTED_EXCLUSIONS[source.info.id]
        rules[check.rule_id] += 1
    assert rules == Counter({LicenseCheckRule.RESTRICTED: 5, LicenseCheckRule.MISSING: 2})


def test_license_excluded_sources_are_declared_but_never_selectable():
    runnable = runnable_sources()
    declared = all_sources()
    for source_id in EXPECTED_EXCLUSIONS:
        source = declared[source_id]
        assert EXCLUDED_TAG in source.info.tags
        assert source.declaration.status == "Excluded"
        assert source.pipeline is None
        assert source.name not in runnable
