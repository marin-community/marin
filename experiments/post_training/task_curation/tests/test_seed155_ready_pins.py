# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_ready_pins
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources


def test_ready_pins_declare_full_upstream_populations_with_license_receipts():
    declared = all_sources()
    sources = seed155_ready_pins.sources()
    assert {source.info.id for source in sources} == {
        "LiberCoders:CLI-Gym",
        "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1",
        "ProgramGym:programgym-1648",
    }
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        receipt = source.info.license_receipt
        assert receipt is not None
        dataset = source.dataset
        assert dataset is not None
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3})

    by_id = {source.info.id: source for source in sources}
    assert isinstance(by_id["LiberCoders:CLI-Gym"].config, PrebuiltCohort)
    assert by_id["LiberCoders:CLI-Gym"].config.expected_rows == 1655
    assert isinstance(by_id["Nvidia:Nemotron-RL-Finance-Tool-Calling-v1"].config, PrebuiltCohort)
    assert by_id["Nvidia:Nemotron-RL-Finance-Tool-Calling-v1"].config.expected_rows == 90307
    programgym = by_id["ProgramGym:programgym-1648"]
    assert isinstance(programgym.config, CurationRecipe)
    assert isinstance(programgym.config.source, HarborRepoSource)
    assert programgym.config.source.repo == seed155_ready_pins.PROGRAMGYM_REPO
    assert programgym.config.source.revision == seed155_ready_pins.PROGRAMGYM_REVISION
