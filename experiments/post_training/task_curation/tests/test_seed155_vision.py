# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_vision
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_vision_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_vision.sources()
    assert len(sources) == 4
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert source.info.id in declared
        receipt = source.info.license_receipt
        assert receipt is not None
        dataset = source.dataset
        assert dataset is not None
        assert dataset.name.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision)
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.endswith(f"/{dataset.revision}/README.md")
        cohort = source.config
        assert isinstance(cohort, PrebuiltCohort)
        assert cohort.expected_rows > 0
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 2, LicenseCheckRule.CUSTOM: 1, LicenseCheckRule.MISSING: 1})


def test_license_failing_sources_are_declared_but_never_selectable():
    """A cohort whose upstream license fails admission stays declared and out of selection."""
    runnable = runnable_sources()
    declared = {source.info.id: source for source in seed155_vision.sources()}
    excluded = {"MBZUAI:medix-rl-data", "extreme1228:ScaleCUA"}
    admitted = {"datajuicer:VeriSciQA", "FineEnvs:geoguesser-tasks"}

    for source_id in excluded:
        source = declared[source_id]
        assert EXCLUDED_TAG in source.info.tags
        assert source.declaration.status == "Excluded"
        assert source.name not in runnable
    for source_id in admitted:
        source = declared[source_id]
        assert EXCLUDED_TAG not in source.info.tags
        assert source.declaration.status == "Available"
        assert source.name in runnable
