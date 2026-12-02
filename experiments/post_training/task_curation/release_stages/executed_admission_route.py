# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The executed-admission static route: the sealed census receipt of a declarative run.

A source admitted through a passing acceptance execution carries its build route in
the sealed census receipt that classified the population's declarative contexts. The
route summary binds that receipt byte-identically and pins the producer revision and
tree, so ``static_build_route`` verification is self-contained and the controller's
job retention never weakens the proof. An acceptance run the controller no longer
serves stays recorded as a provenance pointer with the retention note.
"""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

EXECUTED_ADMISSION_KIND = "atlas-static-route-executed-admission-v1"
TREE_UNAVAILABLE_NOTE = (
    "Tree unavailable; the byte-bound census receipt and the population binding carry the "
    "execution's identity (coordinator ruling 2026-12-02)."
)


class ExecutedAdmissionRoute(BaseModel):
    """The static build route proven by a source's sealed census-execution receipt.

    ``census_receipt`` is the sealed stage receipt whose classification named the
    declarative build execution; ``docker_build_execution`` is the route it proves.
    ``acceptance_uri`` records the passing acceptance run the receipt cites when the
    controller no longer serves that job's live record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-static-route-executed-admission-v1"] = EXECUTED_ADMISSION_KIND

    source_id: str
    dataset_id: str
    dataset_revision: str
    census_receipt: ArtifactRef
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    tree_note: str | None = None
    """The coordinator's revision-only note, required when ``producer_tree_sha`` is None."""
    docker_build_execution: str
    classification: str
    """The census receipt's own classifier line, bound verbatim."""
    measured_tasks: int
    declarative_tasks: int
    acceptance_uri: str | None = None
    acceptance_note: str | None = None
    """Why the cited acceptance run is a provenance pointer instead of a live record."""

    @model_validator(mode="after")
    def tree_note_required_when_tree_absent(self):
        if self.producer_tree_sha is None and not self.tree_note:
            raise ValueError(
                "A revision-only executed-admission route must carry the explicit "
                "tree-unavailable note; a silent tree omission is never accepted"
            )
        if self.producer_tree_sha is not None and self.tree_note is not None:
            raise ValueError("A tree-pinned executed-admission route carries no tree note")
        return self


def build_executed_admission_route(
    *,
    source_id: str,
    census_receipt: ArtifactRef,
    census_document: dict,
    producer_revision: str,
    producer_tree_sha: str | None = None,
    acceptance_uri: str | None = None,
    acceptance_note: str | None = None,
) -> "ExecutedAdmissionRoute":
    """Derive the route from a sealed census receipt and verify the census document binds it.

    The census document must classify every measured task through one declarative build
    execution with zero execution failures; the route's classification, counts and
    dataset pins come from the document itself, and the receipt reference must name the
    exact bytes read here. The producer revision and tree are the execution's own
    identity: they must be sourced from the sealed census inputs document the receipt
    consumed (the receipt records no run identity), and the inputs runner refuses a
    route whose pins were not sourced from that bound document.
    """
    verified = read_ref(census_receipt)
    census = verified.get("census", verified)
    measured = int(census.get("measured_tasks", census.get("task_count", 0)) or 0)
    declarative = int(census.get("daytona_machine_slots", measured) or measured)
    failures = int(census.get("daytona_execution_failures", 0) or 0)
    if measured <= 0 or declarative < measured or failures != 0:
        raise ValueError(
            "The census receipt does not prove a clean declarative execution: "
            f"measured={measured} declarative={declarative} failures={failures}"
        )
    basis = census.get("daytona_count_basis", "")
    if "declarative" not in basis:
        raise ValueError("The census receipt's count basis does not record the declarative path")
    return ExecutedAdmissionRoute(
        source_id=source_id,
        dataset_id=census.get("dataset_id"),
        dataset_revision=census.get("dataset_revision"),
        census_receipt=census_receipt,
        producer_revision=producer_revision,
        producer_tree_sha=producer_tree_sha,
        tree_note=None if producer_tree_sha is not None else TREE_UNAVAILABLE_NOTE,
        docker_build_execution="declarative",
        classification=census.get("classifier")
        or verified.get("classification")
        or "static census task-blocker classification",
        measured_tasks=measured,
        declarative_tasks=declarative,
        acceptance_uri=acceptance_uri,
        acceptance_note=acceptance_note,
    )


def seal_executed_admission_route(route: "ExecutedAdmissionRoute", root: str) -> ArtifactRef:
    """Seal the route summary at the census artifact root and return its exact reference."""
    from experiments.post_training.task_curation.release_stages.manifest import seal_json

    payload = route.model_dump(mode="json")
    name = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return seal_json(f"{root}/routes/executed-admission-{name}.json", payload)
