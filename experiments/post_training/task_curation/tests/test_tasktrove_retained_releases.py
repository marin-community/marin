# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The TaskTrove QA retention releases admit from their published pins."""

from experiments.post_training.task_curation.datasets.tasktrove_retained_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_retained_population() -> None:
    """Each declaration carries the exact pin its retention publication recorded."""
    declared = sources()
    assert len(declared) == 8
    by_id = {source.info.id: source for source in declared}
    expected = {
        "TaskTrove:tasktrove-knowledge-openqa-qa": 122314,
        "TaskTrove:tasktrove-math_gym-qa": 3922,
        "TaskTrove:tasktrove-math_openreasoning-qa": 42606,
        "TaskTrove:tasktrove-math_oracle-qa": 57403,
        "TaskTrove:tasktrove-math_prism-qa": 2220,
        "TaskTrove:tasktrove-puzzles-qa": 6921,
        "TaskTrove:tasktrove-safety-qa": 44939,
        "TaskTrove:tasktrove-science-openqa-qa": 150644,
    }
    assert set(by_id) == set(expected)
    for source_id, rows in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert source.config.expected_rows == rows
        assert len(source.config.tasks_parquet_sha256) == 64
        assert source.info.count == rows
        require_accepted_task_format(source)
