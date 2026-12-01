# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The native terminal-environment releases admit from their qualified execution pins."""

from experiments.post_training.task_curation.datasets.terminal_releases import sources
from experiments.post_training.task_curation.sources import require_accepted_task_format


def test_each_release_pins_its_qualified_execution_cohort() -> None:
    """Each declaration carries the exact pin its execution qualification published."""
    declared = sources()
    assert len(declared) == 3
    by_id = {source.info.id: source for source in declared}
    expected = {
        "Lego-X:Terminal-Lego-15k": (
            "open-athena/terminal-lego-root-delivery-qualified-ruled-subset-20261129-v2",
            "e5055f98c1e5351a06621014da4106be8936322a",
            1215,
        ),
        "Lite-Coder:LiteCoder-Terminal-RL-preview": (
            "open-athena/litecoder-file-state-qualified-20261123-b-v1",
            "ac69555e731ec72b83104f8c208aa9b7c88e1bc2",
            25,
        ),
        "TerminalWorld:TerminalWorld": (
            "open-athena/terminalworld-terminalworld-a9818dbb-retained-20261124-b-final-tw-seven",
            "7a6cfbda8afd30a91a60c27e0a2877141b0c611d",
            2,
        ),
    }
    assert set(by_id) == set(expected)
    for source_id, (repo, revision, rows) in expected.items():
        source = by_id[source_id]
        assert source.config is not None
        assert (source.config.repo, source.config.revision, source.config.expected_rows) == (repo, revision, rows)
        assert source.info.count == rows
        require_accepted_task_format(source)
