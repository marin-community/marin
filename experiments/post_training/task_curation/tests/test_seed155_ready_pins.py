# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license

from experiments.post_training.task_curation.datasets import seed155_ready_pins
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_ready_pin_sources_are_runnable_with_pinned_permissive_cohorts():
    sources = seed155_ready_pins.sources()
    assert {source.info.id for source in sources} == {
        "LiberCoders:CLI-Gym",
        "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1",
        "ProgramGym:programgym-1648",
    }
    declared = all_sources()
    runnable = runnable_sources()
    for source in sources:
        cohort = source.config
        assert isinstance(cohort, PrebuiltCohort)
        assert declared[source.info.id].config == cohort
        assert source.name in runnable
        assert runnable[source.name].declaration.dataset_id == cohort.repo
        assert cohort.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
        assert cohort.expected_rows > 0
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.source_id, receipt.dataset_id, receipt.revision) == (
            source.info.id,
            cohort.repo,
            cohort.revision,
        )
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
