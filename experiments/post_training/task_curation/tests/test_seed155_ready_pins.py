# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, LicenseClass, check_license

from experiments.post_training.task_curation.datasets import seed155_ready_pins
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_ready_pin_sources_are_runnable_with_pinned_release_counts_and_permissive_licenses():
    declared = all_sources()
    runnable = runnable_sources()
    expected = {
        "LiberCoders:CLI-Gym": (
            1655,
            "open-athena/seed155-cli-gym-repair-2fb25f65",
            "60b5274236787387c1904ad30fa43224d2dd6260",
            "apache-2.0",
        ),
        "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1": (
            90307,
            "open-athena/seed155-nvidia-nemotron-rl-finance-tool-calling-v1-repair-2fb25f65",
            "fd5e1978a2d8fdafa49719207cb97562eb6db579",
            "openmdw-1.1",
        ),
        "ProgramGym:programgym-1648": (
            8,
            "open-athena/seed155-programgym-programgym-1648",
            "3023ac5b2c13d7045c6fe75def94b017dacf5971",
            "mit",
        ),
    }
    sources = {source.info.id: source for source in seed155_ready_pins.sources()}
    assert set(sources) == set(expected)
    for source_id, (rows, repo, revision, license_id) in expected.items():
        source = sources[source_id]
        assert declared[source_id].declaration.name == source.name
        assert runnable[source.name].declaration.dataset_id == repo
        assert runnable[source.name].declaration.dataset_revision == revision
        assert isinstance(source.config, PrebuiltCohort)
        assert (source.config.repo, source.config.revision, source.config.expected_rows) == (repo, revision, rows)
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (repo, revision)
        assert receipt.license_ids == (license_id,)
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
