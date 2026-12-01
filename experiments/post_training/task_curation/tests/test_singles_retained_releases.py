# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The single-population retention releases admit from their published pins."""

from experiments.post_training.task_curation.datasets.singles_retained_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_retained_population() -> None:
    """Each declaration carries the exact pin its retention publication recorded."""
    declared = sources()
    assert len(declared) == 6
    by_id = {source.info.id: source for source in declared}
    expected = {
        "AllenAI:Dolci-Think-SFT-Clean-v2/precise-if": 132151,
        "FWeindel:validated-tasks/mimo_v1": 2509,
        "OpenResearcher:OpenResearcher-Dataset": 283,
        "ScienceOne:S1-DeepResearch-15k": 14999,
        "SynthLabs:Big-Math-RL-Verified": 239611,
        "Yatin:Edge-Agent-Reasoning-WebSearch-260K": 260293,
    }
    assert set(by_id) == set(expected)
    for source_id, rows in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert source.config.expected_rows == rows
        assert len(source.config.tasks_parquet_sha256) == 64
        assert source.info.count == rows
        require_accepted_task_format(source)
