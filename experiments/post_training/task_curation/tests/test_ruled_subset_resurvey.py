# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A registry race refreshes overlap without substituting another publication."""

import pytest

from experiments.post_training.task_curation.ingest_stages.registry_update import RegistryPointers
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.ruled_subset_overlap import SubsetOverlap
from experiments.post_training.task_curation.ruled_subset_resurvey import (
    SubsetResurveyRequest,
    SubsetResurveyResult,
    select_subset_overlap,
)
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference


def selected_registry(letter):
    pointer = RegistryReference(repo="fixture/registry", revision=letter * 40, path="index.json", sha256=letter * 64)
    return RegistryPointers(fingerprints=pointer, locators=pointer)


def overlap_at(registry, name):
    return SubsetOverlap(
        registry=registry,
        fingerprint=FingerprintReference(
            uri=f"memory://{name}/fingerprints.json", sha256="d" * 64, input_sha256="e" * 64
        ),
        locators=ArtifactRef(uri=f"memory://{name}/locators.json", sha256="f" * 64),
    )


@pytest.fixture
def registry_race():
    publication = ArtifactRef(uri="memory://fixed-publication/result.json", sha256="c" * 64)
    original = overlap_at(selected_registry("a"), "original")
    refreshed = overlap_at(selected_registry("b"), "refreshed")
    request = SubsetResurveyRequest(
        publication=publication,
        registry=refreshed.registry,
        catalog=ArtifactRef(uri="memory://current-catalog.json", sha256="a" * 64),
        artifact_root="memory://resurvey",
        cluster="fixture-region",
        region_prefix="memory://",
        producer_revision="e" * 40,
        job_name="registered-resurvey",
    )
    result = SubsetResurveyResult(
        publication=publication,
        source_id="Fixture:subset",
        request=request,
        execution_job=request.job_name,
        producer_revision=request.producer_revision,
        overlap=refreshed,
    )
    return publication, original, result


def test_registry_race_selects_new_overlap_and_keeps_the_fixed_publication(registry_race):
    publication, original, result = registry_race
    assert select_subset_overlap(publication, result.source_id, original, None) == original
    selected = select_subset_overlap(publication, result.source_id, original, result)
    assert selected.registry == selected_registry("b") and original.registry == selected_registry("a")
    assert selected.fingerprint.uri == "memory://refreshed/fingerprints.json"
    assert result.publication == publication


@pytest.mark.parametrize("foreign", ["publication", "source", "registry", "execution"])
def test_registry_race_cannot_borrow_an_unrelated_refresh(registry_race, foreign):
    publication, original, result = registry_race
    if foreign == "publication":
        result = result.model_copy(update={"publication": publication.model_copy(update={"sha256": "9" * 64})})
    elif foreign == "source":
        result = result.model_copy(update={"source_id": "Fixture:other"})
    elif foreign == "registry":
        result = result.model_copy(
            update={"overlap": result.overlap.model_copy(update={"registry": selected_registry("c")})}
        )
    else:
        result = result.model_copy(update={"execution_job": "another-job"})
    with pytest.raises(ValueError, match="overlap refresh differs"):
        select_subset_overlap(publication, "Fixture:subset", original, result)
