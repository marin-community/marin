# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build executed-admission routes from a source's sealed execution receipts.

A source whose r40-era admission predates the November-30 build-route strictness
still carries sealed execution evidence: the grading receipt that classified its
whole population, and the definition-qualification index that MATCHED its current
definition with an executed static probe. This module binds that evidence into
one :class:`ExecutedAdmissionRoute` per source under the swesmith rules:

- the census receipt is the sealed grading receipt, bound byte-identically, and
  it must record a fully matched assessment of the declared population;
- the producer pins are the qualification index's own definition revision and
  tree (the qualification execution's identity, both recorded 40-hex shas);
- the comparison receipt rides as the provenance pointer recording MATCHED.

No evidence is inferred: every field is read from the bound receipts, and a
receipt that does not prove a clean, complete execution refuses the route.
"""


from experiments.post_training.task_curation.release_stages.executed_admission_route import (
    ExecutedAdmissionRoute,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

ROUTES_MANIFEST_KIND = "atlas-executed-admission-routes-v1"
NO_DOCKER_BUILD_NOTE = "no docker build"


def read_routes_manifest(reference: ArtifactRef) -> dict[str, dict]:
    """Digest-verify the sealed routes manifest and return its per-source entries.

    Every entry must record its measured docker counts; a docker-carrying
    source must carry its sealed route reference, and a zero-docker source must
    record the explicit no-docker note instead of a silent omission.
    """
    document = read_ref(reference)
    if document.get("kind") != ROUTES_MANIFEST_KIND:
        raise ValueError(f"routes manifest kind is {document.get('kind')!r}, expected {ROUTES_MANIFEST_KIND!r}")
    sources = document.get("sources") or {}
    if not sources:
        raise ValueError("routes manifest carries no sources")
    for source_id, entry in sources.items():
        counts = entry.get("docker_build_tasks") or {}
        for location in ("environment_requirements", "grader_environment"):
            count = counts.get(location)
            if not isinstance(count, int) or count < 0:
                raise ValueError(f"routes manifest entry for {source_id} lacks its measured {location} count")
        route = entry.get("route")
        if counts["environment_requirements"] > 0 or counts["grader_environment"] > 0:
            if route is None:
                raise ValueError(f"docker-carrying source lacks its executed-admission route: {source_id}")
            ArtifactRef.model_validate(route)
        elif route is None and entry.get("note") != NO_DOCKER_BUILD_NOTE:
            raise ValueError(f"zero-docker source lacks the explicit no-docker note: {source_id}")
    return sources


def build_route_from_grading_receipt(
    *,
    source_id: str,
    grading_receipt: ArtifactRef,
    qualification_index: ArtifactRef,
    comparison_receipt: ArtifactRef,
    declaration: dict,
) -> ExecutedAdmissionRoute:
    """Derive the executed-admission route from a source's sealed execution receipts.

    The grading receipt must bind the declared population exactly — same source,
    same dataset pin, same measured count — and record every assessed task as
    matched with no missing artifacts. The qualification index must carry this
    source as MATCHED with an executed static probe whose tasks all passed, and
    its recorded definition revision and tree become the route's producer pins
    (the qualification execution's own identity). The comparison receipt rides
    as the provenance pointer that recorded the MATCHED state.
    """
    document = read_ref(grading_receipt)
    if document.get("source_id") != source_id:
        raise ValueError(f"Grading receipt belongs to {document.get('source_id')!r}, not {source_id!r}")
    binding = declaration.get("actor_census_input") or {}
    receipt_input = document.get("input") or {}
    if receipt_input.get("dataset_id") != binding.get("dataset_id") or (
        receipt_input.get("dataset_revision") != binding.get("dataset_revision")
    ):
        raise ValueError(f"Grading receipt population differs from the declared census input for {source_id}")
    if receipt_input.get("measured_tasks") != binding.get("measured_tasks"):
        raise ValueError(f"Grading receipt measured tasks differ from the declaration for {source_id}")
    evidence = document.get("evidence") or {}
    status_counts = evidence.get("status_counts") or {}
    assessed = evidence.get("assessed_tasks")
    matched = status_counts.get("matched")
    if assessed is None or matched != assessed or matched != binding.get("measured_tasks"):
        raise ValueError(
            f"Grading receipt does not prove a fully matched execution for {source_id}: "
            f"assessed={assessed} matched={matched} declared={binding.get('measured_tasks')}"
        )
    if status_counts.get("mismatched") or len(status_counts) != 1:
        raise ValueError(f"Grading receipt records statuses other than matched for {source_id}")
    declared_counts = evidence.get("declared_counts") or {}
    required_counts = evidence.get("required_counts") or {}
    if declared_counts != required_counts or not required_counts:
        raise ValueError(
            f"Grading receipt does not declare every required artifact for {source_id}: "
            f"declared={declared_counts} required={required_counts}"
        )
    reason_counts = evidence.get("reason_counts") or {}
    reasons = [reason for reason, count in reason_counts.items() if count]
    if len(reasons) != 1 or reason_counts[reasons[0]] != matched:
        raise ValueError(f"Grading receipt does not carry one classification covering the population for {source_id}")

    index = read_ref(qualification_index)
    qualified = (index.get("qualified") or {}).get(source_id)
    if qualified is None:
        raise ValueError(f"Qualification index does not carry {source_id}")
    if qualified.get("state") != "MATCHED":
        raise ValueError(f"Qualification index state for {source_id} is {qualified.get('state')!r}, not MATCHED")
    definition = qualified.get("definition") or {}
    producer_revision = definition.get("revision")
    producer_tree_sha = definition.get("tree_sha")
    if not producer_revision or not producer_tree_sha:
        raise ValueError(f"Qualification index records no definition revision/tree for {source_id}")

    comparison = read_ref(comparison_receipt)
    recorded = comparison.get("comparison") or comparison
    if recorded.get("source_id") != source_id or recorded.get("state") != "MATCHED":
        raise ValueError(f"Comparison receipt does not record MATCHED for {source_id}")
    comparison_definition = recorded.get("current_definition") or {}
    if comparison_definition.get("revision") != producer_revision or (
        comparison_definition.get("tree_sha") != producer_tree_sha
    ):
        raise ValueError(f"Comparison receipt definition differs from the qualification index for {source_id}")
    probe_reference = comparison.get("current_probe")
    if probe_reference is None:
        raise ValueError(f"Comparison receipt records no executed probe for {source_id}")
    probe = read_ref(ArtifactRef.model_validate(probe_reference))
    probe_tasks = probe.get("tasks") or []
    if (
        probe.get("execution") != "executed"
        or not probe_tasks
        or any(task.get("state") != "passed" for task in probe_tasks)
    ):
        raise ValueError(f"Comparison probe does not record a fully passed execution for {source_id}")

    return ExecutedAdmissionRoute(
        source_id=source_id,
        dataset_id=receipt_input.get("dataset_id"),
        dataset_revision=receipt_input.get("dataset_revision"),
        census_receipt=grading_receipt,
        producer_revision=producer_revision,
        producer_tree_sha=producer_tree_sha,
        docker_build_execution="declarative",
        classification=reasons[0],
        measured_tasks=matched,
        declarative_tasks=matched,
        acceptance_uri=comparison_receipt.uri,
        acceptance_note=(
            "Provenance pointer: the sealed comparison receipt that recorded MATCHED for this "
            "source's current definition in the 2026.11.28-v3 drift reverification."
        ),
    )
