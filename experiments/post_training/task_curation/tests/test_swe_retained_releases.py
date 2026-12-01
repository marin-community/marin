# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The software-engineering and math retention releases admit from their published pins."""

from experiments.post_training.task_curation.datasets.swe_retained_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_retained_population() -> None:
    """Each declaration carries the exact pin its retention publication recorded."""
    declared = sources()
    assert len(declared) == 4
    by_id = {source.info.id: source for source in declared}
    expected = {
        "PrimeIntellect:PrimeIntellect/SWE-Lego-Real-Data-Verified": 4264,
        "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified": 1929,
        "RST:laion/rts-1k-rootless-apptainer": 621,
        "RenaissanceLabsEU:math": 477,
    }
    assert set(by_id) == set(expected)
    for source_id, rows in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert source.config.expected_rows == rows
        assert len(source.config.tasks_parquet_sha256) == 64
        assert source.info.count == rows
        require_accepted_task_format(source)
