# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry a sealed admission past infrastructure-unavailable current controls."""

from typing import Literal

from finestore.rl.curation import ContentEvidenceReference
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    ComparisonState,
    DefinitionComparison,
    DefinitionProbe,
    ProbeState,
)
from experiments.post_training.task_curation.release_stages.reverification_index import (
    DefinitionQualification,
    checked_comparison,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan


class DefinitionAdmission(BaseModel):
    """One ruled carry: the paired comparison stays UNAVAILABLE with zero changed tasks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    current_input: dict
    plan: ArtifactRef
    comparison: ArtifactRef
    ruling: ContentEvidenceReference
    basis: str = Field(min_length=1)


class ReverificationAdmissions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-reverification-admissions-v1"] = "atlas-reverification-admissions-v1"
    sources: tuple[DefinitionAdmission, ...] = Field(min_length=1)


def read_admissions(reference: ArtifactRef) -> dict[str, DefinitionAdmission]:
    """Read the pinned request and validate each carry against its frozen evidence."""
    request = ReverificationAdmissions.model_validate(read_ref(reference))
    result = {}
    for source in request.sources:
        if source.source_id in result:
            raise ValueError("A re-verification admission repeats a source")
        plan = ReverificationPlan.model_validate(read_ref(source.plan))
        frozen = next((row for row in plan.sources if row.source_id == source.source_id), None)
        if frozen is None or frozen.mode != "controls" or frozen.current_input != source.current_input:
            raise ValueError(f"Admission does not freeze the carried controls source: {source.source_id}")
        comparison = checked_comparison(frozen, source.comparison, read_ref)
        if comparison.state is not ComparisonState.UNAVAILABLE or comparison.changed_tasks:
            raise ValueError("A carried admission requires zero changed tasks and an unavailable current arm")
        if not comparison.unavailable_tasks:
            raise ValueError("A carried admission requires at least one infrastructure-unavailable task")
        document = read_ref(source.comparison)
        old = DefinitionProbe.model_validate(read_ref(ArtifactRef.model_validate(document["old"])))
        if any(task.state is not ProbeState.PASSED for task in old.tasks):
            raise ValueError("A carried admission requires a fully conclusive old arm")
        ruling = read_ref(ArtifactRef.model_validate(source.ruling.model_dump()))
        if (
            ruling["decision"] != "carry-sealed-admission"
            or source.source_id not in ruling["sources"]
            or not ruling["coordinator_message_id"]
        ):
            raise ValueError("Admission differs from its pinned carry ruling")
        result[source.source_id] = source
    return result


def admitted_qualification(source: DefinitionAdmission) -> DefinitionQualification:
    """Mint the ruled carry row the gate's live freshness measurement consumes."""
    plan = ReverificationPlan.model_validate(read_ref(source.plan))
    frozen = next(row for row in plan.sources if row.source_id == source.source_id)
    comparison = DefinitionComparison.model_validate(read_ref(source.comparison)["comparison"])
    return DefinitionQualification(
        source_id=source.source_id,
        current_input=source.current_input,
        definition=frozen.current_definition,
        sample=comparison.sample,
        comparison=source.comparison,
        state=ComparisonState.MATCHED,
    )
