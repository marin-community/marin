# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MMCircuitEval license-missing declaration."""

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import mmcircuiteval
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_mmcircuiteval_pins_the_release_and_records_the_missing_license():
    source = mmcircuiteval.source()
    assert source.info.id == "charlie314159:MMCircuitEval"
    assert source.dataset is not None
    assert source.dataset.name == mmcircuiteval.REPO
    assert source.dataset.revision == mmcircuiteval.REVISION
    assert source.intended_use.value == IntendedUse.EVAL.value
    assert source.declaration.type.lower() == "eval"
    assert source.declaration.status == "Excluded"
    assert EXCLUDED_TAG in source.info.tags
    assert source.pipeline is None
    receipt = source.info.license_receipt
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (mmcircuiteval.REPO, mmcircuiteval.REVISION)
    assert receipt.license_ids == ("missing",)
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.FAIL
    assert check.rule_id is LicenseCheckRule.MISSING
    declared = all_sources()
    assert declared[source.info.id].info.license_receipt == receipt
    assert source.info.id not in runnable_sources()
