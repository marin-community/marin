# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The sealed, eval and tool-free releases admit from their qualified pins."""

from experiments.post_training.task_curation.datasets.mixed_prepared_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_qualified_cohort() -> None:
    """Each declaration carries the exact pin its qualification published."""
    declared = sources()
    assert len(declared) == 4
    by_id = {source.info.id: source for source in declared}
    expected = {
        "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124": (
            "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1",
            "adaba5629b54ca31f8e6055ae2ae680d5555fd49",
            7207,
        ),
        "TaskTrove:laion__exp_rpt_crosscodeeval-python-v2": (
            "open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1",
            "5c1270d7d2ec851e65d360e8efe752c556fe14ea",
            500,
        ),
        "marin-community:mcp-atlas-easy": (
            "open-athena/mcp-atlas-easy-eval-20261123-b-v1",
            "2ddca029a76af5b509105f9910066f822c711b98",
            220,
        ),
        "OpenAthena:pdbthink-coordinate-tasks": (
            "open-athena/pdbthink-coordinate-tasks-oracle-qualified-20261122-b-v1",
            "25265b8ecb2155015eae283fa383452d1a439ffa",
            46805,
        ),
    }
    assert set(by_id) == set(expected)
    for source_id, (repo, revision, rows) in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert (source.config.repo, source.config.revision, source.config.expected_rows) == (repo, revision, rows)
        assert source.info.count == rows
        require_accepted_task_format(source)
