# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The forge-main cohort binds as an agentic TaskCompendium release."""

from experiments.post_training.task_curation.datasets.campaign_releases import sources
from experiments.post_training.task_curation.source import TaskFormat


def test_forge_main_binds_the_published_cohort():
    source = next(source for source in sources() if source.info.id == "Marin:forge-main-20261117")
    config = source.config
    assert config is not None
    # The cohort is runnable only through the prebuilt importer at the pinned revision.
    assert source.pipeline is not None and source.pipeline.__name__ == "import_prebuilt"
    assert source.intended_use.value == "train"
    assert source.info.count == 4000
    assert source.info.dataset is not None
    assert source.info.dataset.revision == "2f1155cb0278fbb3dd4ee5b0685ae68800d2a143"
    # An agentic release must declare a task-directory format the selection gate accepts.
    assert "agentic" in source.info.tags
    assert source.info.task_format is TaskFormat.TASKCOMPENDIUM
