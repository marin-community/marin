# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The acceptance-control sample window behavior."""

import pytest

from experiments.post_training.task_curation.acceptance_controls import sample_window


def _tasks(count: int) -> list[str]:
    return [f"task-{index}" for index in range(count)]


def test_head_sample_is_the_default_window():
    assert sample_window(_tasks(20), offset=0, sample=12) == [f"task-{i}" for i in range(12)]


def test_offset_reaches_a_mixed_cohort_tail_family():
    # The curriculum-easy heavy rows sit at the tail: offset 495 samples the 10
    # heavy tasks a plain head sample would never reach.
    tasks = [f"pytest-{i}" for i in range(495)] + [f"heavy-{i}" for i in range(10)]
    window = sample_window(tasks, offset=495, sample=10)
    assert window == [f"heavy-{i}" for i in range(10)]


def test_offset_window_stops_at_the_population_end():
    assert sample_window(_tasks(5), offset=3, sample=10) == ["task-3", "task-4"]


def test_negative_offset_fails_closed():
    with pytest.raises(ValueError, match="negative"):
        sample_window(_tasks(5), offset=-1, sample=12)
