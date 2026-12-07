# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a swesmith-only census inputs document carrying its executed-admission route.

The release census skips gate-demoted sources, so the route-bearing re-measurement
runs as its own census with its own inputs document: one CensusSourceRow for the
source, its frozen declaration and population pin, and the executed-admission
route reference in ``build_route`` so ``static_task_blockers`` classifies through
the recorded route instead of refusing.
"""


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
    inputs_document: dict,
    acceptance_uri: str,
    acceptance_note: str,
) -> ExecutedAdmissionRoute:
    """Derive the executed-admission route from the bound census inputs document.

    The producer revision and tree are the execution's own identity, sourced from the
    sealed census inputs document the receipt consumed — never from the converter
    lineage, which rides transitively in the receipt's declared binding. A tree pin the
    inputs document does not record refuses here; the coordinator's ruling decides
    between sourcing it elsewhere and a revision-only route.
    """
    producer = inputs_document.get("producer") or {}
    producer_revision = producer.get("revision")
    if not producer_revision:
        raise ValueError(
            "The bound census inputs document records no producer revision; "
            "the route's execution identity has no source."
        )
    producer_tree_sha = producer.get("tree_sha")
    if producer_tree_sha is None:
        # Coordinator ruling 2026-12-02: revision-only is the accepted shape; the
        # explicit tree-unavailable note is mandatory, so the omission is recorded,
        # never silent.
        return build_executed_admission_route(
            source_id=source_id,
            census_receipt=census_receipt,
            census_document=read_ref(census_receipt),
            producer_revision=producer_revision,
            producer_tree_sha=None,
            acceptance_uri=acceptance_uri,
            acceptance_note=acceptance_note,
        )
    return build_executed_admission_route(
        source_id=source_id,
        census_receipt=census_receipt,
        census_document=read_ref(census_receipt),
        producer_revision=producer_revision,
        producer_tree_sha=producer_tree_sha,
        acceptance_uri=acceptance_uri,
        acceptance_note=acceptance_note,
    )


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
