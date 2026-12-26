# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The NeMo native intake populations are imported at their published canonical pins."""

from dataclasses import replace

import pytest

from experiments.post_training.task_curation.datasets import nemo_mcqa, nemo_structured
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.sources import all_sources


@pytest.mark.parametrize(
    ("module", "source_id", "cohort_repo", "cohort_revision", "rows"),
    [
        (
            nemo_structured,
            "Nemotron:Nemotron-RL-instruction_following-structured_outputs",
            "open-athena/nemo-structured-outputs-train-20261124-b-v1",
            "5ded632a368b9a7665f08f94348f46346789e7d7",
            9213,
        ),
        (
            nemo_mcqa,
            "Nemotron:Nemotron-RL-knowledge-mcqa",
            "open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
            "e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
            612282,
        ),
    ],
)
def test_the_intake_population_is_the_published_canonical_cohort(module, source_id, cohort_repo, cohort_revision, rows):
    """The declaration reads the published cohort back instead of converting the upstream rows."""
    source = module.source()
    assert isinstance(source.config, PrebuiltCohort)
    assert source.pipeline is import_canonical_prebuilt
    assert (source.config.repo, source.config.revision, source.config.expected_rows) == (
        cohort_repo,
        cohort_revision,
        rows,
    )
    assert source.config.files == ("tasks.parquet",)
    assert source.dataset.name == cohort_repo
    assert source.dataset.revision == cohort_revision


@pytest.mark.parametrize(
    ("module", "source_id"),
    [
        (nemo_structured, "Nemotron:Nemotron-RL-instruction_following-structured_outputs"),
        (nemo_mcqa, "Nemotron:Nemotron-RL-knowledge-mcqa"),
    ],
)
def test_the_intake_population_serves_from_the_catalog(module, source_id):
    """The ported declaration reaches the catalog under its served identity."""
    source = all_sources()[source_id]
    assert source is not None
    assert source.config.name == module.COHORT.name
    assert source.declaration.status == "Available"
    assert source.declaration.dataset_id == module.COHORT.repo
    assert source.declaration.dataset_revision == module.COHORT.revision


def test_a_cohort_whose_pin_drifts_from_its_declaration_is_refused():
    """The current-release pin is checked against the configured cohort, never inferred."""
    source = nemo_structured.source()
    drifted = replace(
        source.config,
        revision="0" * 40,
    )
    with pytest.raises(ValueError, match="Current release must match the configured dataset pin"):
        assert replace(source, config=drifted).current_release
