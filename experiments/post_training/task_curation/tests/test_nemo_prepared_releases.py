# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron prepared-image releases admit from their native qualification pins."""

from experiments.post_training.task_curation.datasets.nemo_prepared_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_qualified_prepared_cohort() -> None:
    """Each declaration carries the exact pin its prepared-image qualification published."""
    declared = sources()
    assert len(declared) == 2
    by_id = {source.info.id: source for source in declared}
    expected = {
        "Nemotron:Nemotron-RL-knowledge-mcqa": (
            "open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
            "e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
            612282,
        ),
        "Nvidia:Nemotron-RL-agent-workplace_assistant": (
            "open-athena/nemotron-workplace-prepared-images-20261125-b-v1",
            "9c2dd9bac71f0c37dc4a5dd0525c4280636b44cd",
            1064,
        ),
    }
    assert set(by_id) == set(expected)
    for source_id, (repo, revision, rows) in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert (source.config.repo, source.config.revision, source.config.expected_rows) == (repo, revision, rows)
        assert source.info.count == rows
        require_accepted_task_format(source)
