# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_bioreason_source_is_declared_runnable_with_permissive_receipt():
    declared = all_sources()
    source = declared["wanglab:bioreason-pro-rl-reasoning-data"]
    assert source in runnable_sources().values()
    cohort = source.config
    assert isinstance(cohort, PrebuiltCohort)
    assert cohort.expected_rows > 0
    assert cohort.intended_use is IntendedUse.TRAIN
    assert cohort.dataset.name == cohort.repo
    assert cohort.dataset.revision == cohort.revision
    receipt = source.info.license_receipt
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
    assert receipt.evidence[0].url == (f"https://huggingface.co/datasets/{cohort.repo}/blob/{cohort.revision}/README.md")
    assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    assert source.info.upstream_url.startswith(
        "https://huggingface.co/datasets/wanglab/bioreason-pro-rl-reasoning-data/tree/"
    )
