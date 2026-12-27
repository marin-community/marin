# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The terminal-agent intake populations are imported at their published canonical pins."""

import pytest

from experiments.post_training.task_curation.datasets import litecoder, mcp_atlas_easy, terminal_lego, terminalworld
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.sources import all_sources

INTAKE = [
    (
        litecoder,
        "Lite-Coder:LiteCoder-Terminal-RL-preview",
        "open-athena/litecoder-file-state-execution-20261123-b-v1",
        "7d187a84d2c1ed62f2fba7fa1815e580d192b1dc",
        48,
    ),
    (
        terminal_lego,
        "Lego-X:Terminal-Lego-15k",
        "open-athena/terminal-lego-root-delivery-20261122-b-v1",
        "cf2932b3e27a8a40cbd1717983cbfa0ae22acefe",
        1241,
    ),
    (
        terminalworld,
        "TerminalWorld:TerminalWorld",
        "open-athena/terminalworld-seven-execution-20261124-b-v1",
        "e4decbb45593a4f0ce3ceb22f7eaf2590a8fe0f1",
        4,
    ),
    (
        mcp_atlas_easy,
        "marin-community:mcp-atlas-easy",
        "open-athena/mcp-atlas-easy-eval-20261123-b-v1",
        "2ddca029a76af5b509105f9910066f822c711b98",
        220,
    ),
]


@pytest.mark.parametrize(("module", "source_id", "cohort_repo", "cohort_revision", "rows"), INTAKE)
def test_an_intake_population_is_the_published_canonical_cohort(module, source_id, cohort_repo, cohort_revision, rows):
    """The declaration reads the published cohort back instead of re-converting the upstream rows."""
    source = module.source()
    assert isinstance(source.config, PrebuiltCohort)
    assert source.pipeline is import_canonical_prebuilt
    assert source.info.id == source_id
    assert (source.config.repo, source.config.revision, source.config.expected_rows) == (
        cohort_repo,
        cohort_revision,
        rows,
    )
    assert source.config.files == ("tasks.parquet",)
    assert source.dataset.name == cohort_repo
    assert source.dataset.revision == cohort_revision


@pytest.mark.parametrize(("module", "source_id", "_repo", "_revision", "_rows"), INTAKE)
def test_an_intake_population_serves_from_the_catalog(module, source_id, _repo, _revision, _rows):
    """The ported declaration reaches the catalog under its served identity."""
    source = all_sources()[source_id]
    assert source.config.name == module.COHORT.name
    assert source.declaration.status == "Available"
    assert source.declaration.dataset_id == module.COHORT.repo
    assert source.declaration.dataset_revision == module.COHORT.revision


def test_mcp_atlas_easy_publishes_as_an_eval_population():
    """Its served tags mark the cohort as an evaluation population."""
    declaration = all_sources()["marin-community:mcp-atlas-easy"].declaration
    assert declaration.type == "eval"
    assert declaration.is_benchmark is False
