# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure unchanged subset bytes against an explicitly selected registry."""

from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.ingest_stages.overlap import baseline_survey_at, review_population
from experiments.post_training.task_curation.ingest_stages.population import fingerprint_population
from experiments.post_training.task_curation.ingest_stages.registry_update import RegistryPointers
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.release_stages.census import declared_binding
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference, fingerprint_input


class SubsetOverlap(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    registry: RegistryPointers
    fingerprint: FingerprintReference
    locators: ArtifactRef


def measure_subset_overlap(
    population: SourceTextPopulation,
    bound: RlDataSource,
    *,
    registry: RegistryPointers,
    catalog: ArtifactRef,
    artifact_root: str,
    region_prefix: str,
    snapshot_id: str,
) -> SubsetOverlap:
    """Fingerprint the complete fixed population and enforce the normal overlap gates."""
    root = StoragePath(artifact_root)
    population_ref = seal(str(root / "population.json"), population.model_dump(mode="json"))
    measured = fingerprint_population(
        bound.info.id,
        declared_binding(bound.declaration, bound.info.id),
        population_ref,
        region_prefix=region_prefix,
    )
    baseline, locations = baseline_survey_at(registry, read_ref(catalog), artifact_root, snapshot_id)
    outputs = review_population(artifact_root, measured, baseline, locations, str(root / "overlap"))
    survey = outputs["survey"]
    return SubsetOverlap(
        registry=registry,
        fingerprint=FingerprintReference(
            uri=survey.uri,
            sha256=survey.sha256,
            input_sha256=canonical_sha256(
                fingerprint_input(bound.declaration.model_dump(mode="json")).model_dump(mode="json")
            ),
        ),
        locators=outputs["locators"],
    )
