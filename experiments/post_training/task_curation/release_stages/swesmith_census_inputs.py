# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a swesmith-only census inputs document carrying its executed-admission route.

The release census skips gate-demoted sources, so the route-bearing re-measurement
runs as its own census with its own inputs document: one CensusSourceRow for the
source, its frozen declaration and population pin, and the executed-admission
route reference in ``build_route`` so ``static_task_blockers`` classifies through
the recorded route instead of refusing.
"""

import json
from pathlib import Path

from experiments.post_training.task_curation.release_stages.census import CensusSourceRow
from experiments.post_training.task_curation.release_stages.executed_admission_route import (
    ExecutedAdmissionRoute,
    build_executed_admission_route,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json


def build_route_from_census_receipt(
    *,
    source_id: str,
    census_receipt: ArtifactRef,
    producer_revision: str,
    producer_tree_sha: str | None,
    acceptance_uri: str,
    acceptance_note: str,
    revision_only: bool = False,
) -> ExecutedAdmissionRoute:
    """Derive the executed-admission route, honoring the coordinator's producer-pin ruling."""
    from experiments.post_training.task_curation.datasets.retained_releases import retained_release_receipts

    retained = retained_release_receipts().get(source_id)
    if retained is None:
        raise ValueError(f"no retained lineage receipt for {source_id}")
    if revision_only:
        if producer_tree_sha is not None:
            raise ValueError("revision_only route must not carry a tree pin")
        route = ExecutedAdmissionRoute(
            source_id=source_id,
            dataset_id=census_document_field(census_receipt, "dataset_id"),
            dataset_revision=census_document_field(census_receipt, "dataset_revision"),
            census_receipt=census_receipt,
            producer_revision=producer_revision,
            producer_tree_sha=None,
            docker_build_execution="declarative",
            classification="staged_census declarative acceptance classification",
            measured_tasks=census_document_field(census_receipt, "measured_tasks"),
            declarative_tasks=census_document_field(census_receipt, "daytona_machine_slots"),
            acceptance_uri=acceptance_uri,
            acceptance_note=acceptance_note,
        )
        return route
    if producer_tree_sha is None:
        raise ValueError("the producer tree sha is required unless the coordinator ruled revision-only")
    return build_executed_admission_route(
        source_id=source_id,
        census_receipt=census_receipt,
        census_document=read_ref(census_receipt),
        producer_revision=producer_revision,
        producer_tree_sha=producer_tree_sha,
        acceptance_uri=acceptance_uri,
        acceptance_note=acceptance_note,
    )


def census_document_field(census_receipt: ArtifactRef, field: str):
    document = read_ref(census_receipt)
    census = document.get("census", document)
    return census.get(field)


def write_census_inputs(
    *,
    source_id: str,
    declaration: dict,
    population_path: str,
    route: ExecutedAdmissionRoute,
    route_reference: ArtifactRef,
    root: str,
) -> ArtifactRef:
    """Seal the single-source census inputs document with the route in build_route."""
    row = CensusSourceRow(
        source_id=source_id,
        declaration=declaration,
        population_path=population_path,
        build_route=route_reference,
    )
    payload = {
        "kind": "atlas-census-inputs-v1",
        "sources": [row.__dict__ | {"build_route": route_reference.model_dump(mode="json")}],
        "executed_admission_route": route.model_dump(mode="json"),
    }
    return seal_json(f"{root}/inputs/census-inputs.json", payload)
