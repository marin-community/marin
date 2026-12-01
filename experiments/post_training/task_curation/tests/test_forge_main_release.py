# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The forge-main cohort binds as an agentic TaskCompendium release."""

from experiments.post_training.task_curation.datasets.campaign_releases import sources
from experiments.post_training.task_curation.source import TaskFormat


def test_forge_main_binds_the_published_cohort():
    source = next(source for source in sources() if source.info.id == "Marin:forge-main-20261117")
    config = source.config
    assert config is not None
    assert (config.repo, config.revision, config.expected_rows, config.intended_use.value) == (
        "open-athena/forge-main-taskcompendium-20261117",
        "2f1155cb0278fbb3dd4ee5b0685ae68800d2a143",
        4000,
        "train",
    )
    assert source.intended_use.value == "train"
    assert source.info.count == 4000
    assert source.info.dataset is not None
    assert source.info.dataset.revision == "2f1155cb0278fbb3dd4ee5b0685ae68800d2a143"
    assert "agentic" in source.info.tags
    assert source.info.task_format is TaskFormat.TASKCOMPENDIUM
