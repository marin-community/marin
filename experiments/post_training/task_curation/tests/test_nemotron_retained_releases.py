# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron instruction-following retention releases admit from their published pins."""

from experiments.post_training.task_curation.datasets.nemotron_retained_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_retained_population() -> None:
    """Each declaration carries the exact pin its retention publication recorded."""
    declared = sources()
    assert len(declared) == 7
    by_id = {source.info.id: source for source in declared}
    expected = {
        "Nemotron:Nemotron-RL-instruction_following-structured_outputs": 9213,
        "Nvidia:Nemotron-RL-Instruction-Following-Citation-Formatting-v1": 9525,
        "Nvidia:Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1": 9036,
        "Nvidia:Nemotron-RL-InverseIFEval-v1": 1000,
        "Nvidia:Nemotron-RL-QA-Abstention-v1": 3150,
        "Nvidia:Nemotron-RL-litmus-bench-v0.2/train": 47118,
        "Nvidia:Nemotron-System-User-Instruction-Hierarchy-v1": 43739,
    }
    assert set(by_id) == set(expected)
    for source_id, rows in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert source.config.expected_rows == rows
        assert len(source.config.tasks_parquet_sha256) == 64
        assert source.info.count == rows
        require_accepted_task_format(source)
