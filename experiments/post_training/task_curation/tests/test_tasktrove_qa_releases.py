# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The TaskTrove QA-format cohorts keep their published pins and served identities."""

import pytest

from experiments.post_training.task_curation.datasets import tasktrove_qa_releases as releases
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.sources import all_sources

QA_RELEASES = [
    ("math_gym", "math-answer", "8b9af73ebed3b62f5a73dacf6c238cf2d82391ef", 3941),
    ("safety", "llm-judge-freeform", "b4f15e07796b5bea1f311892583ecce129efe0fa", 44939),
    ("knowledge-openqa", "qa-short-answer", "f8f83ffcc9779f8314f381a095de2d29525e48dc", 122314),
    ("science-openqa", "llm-judge-freeform", "e3b624988578da13c523fcc3e39e65f752a781ff", 150644),
]


@pytest.mark.parametrize(("name", "family", "revision", "rows"), QA_RELEASES)
def test_a_qa_cohort_imports_its_published_canonical_pin(name, family, revision, rows):
    """The declaration reads the published cohort back instead of re-converting TaskTrove."""
    source = next(source for source in releases.sources() if source.info.upstream_name == name)
    assert isinstance(source.config, PrebuiltCohort)
    assert source.pipeline is import_canonical_prebuilt
    assert source.info.id == f"TaskTrove:tasktrove-{name}-qa"
    assert source.info.family == family
    assert (source.config.name, source.config.version) == (f"{name}-qa", releases.VERSION)
    assert (source.config.repo, source.config.revision, source.config.expected_rows) == (
        f"open-athena/tasktrove-{name}-{releases.CAMPAIGN_SUFFIX}",
        revision,
        rows,
    )
    assert source.current_release.repo == source.config.repo
    assert source.current_release.revision == revision
    assert source.declaration.status == "Available"


def test_every_qa_cohort_reaches_the_catalog_under_its_served_id():
    """Each cohort is selectable from the registry rather than only declared in the module."""
    catalog = all_sources()
    for name, _family, _revision, _rows in QA_RELEASES:
        source = catalog[f"TaskTrove:tasktrove-{name}-qa"]
        assert source.pipeline is import_canonical_prebuilt
        assert source.name == f"{name}-qa"
