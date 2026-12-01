# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The FWeindel validated-task releases admit from their qualified private pins."""

from experiments.post_training.task_curation.datasets.fweindel_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_qualified_cohort() -> None:
    """Each declaration carries the exact pin its qualification published."""
    declared = sources()
    assert len(declared) == 4
    by_id = {source.info.id: source for source in declared}
    expected = {
        "FWeindel:validated-tasks/facet_v2": (
            "open-athena/fweindel-facet-v2-oracle-qualified-20261120-b-facet-v1",
            "a3c1eeae583f54544e3f50c00255d99623a6ff6f",
            775,
        ),
        "FWeindel:validated-tasks/facet_v3": (
            "open-athena/fweindel-facet-v3-oracle-qualified-20261120-b-facet-v1",
            "9fa0b04ac27a692a1ac05d150a6e8bd219c96e18",
            722,
        ),
        "FWeindel:validated-tasks/fineenvs_v2": (
            "open-athena/fweindel-fineenvs-v2-oracle-qualified-20261120-b-v2",
            "d6c199c7b895c9f22153c03fbd02d044d25db6cb",
            2582,
        ),
        "FWeindel:validated-tasks/fineenvs_v3": (
            "open-athena/fweindel-fineenvs-v3-oracle-qualified-20261120-b-v2",
            "6c0d2834431e65823fd3ee08555d55aff6cf83f7",
            351,
        ),
    }
    assert set(by_id) == set(expected)
    for source_id, (repo, revision, rows) in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert (source.config.repo, source.config.revision, source.config.expected_rows) == (repo, revision, rows)
        assert source.info.count == rows
        require_accepted_task_format(source)
