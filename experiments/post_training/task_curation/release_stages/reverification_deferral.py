# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit holds while a ruled row awaits publication and a separate re-seal."""

from typing import Literal

from finestore.rl.curation import ActorCensusInput, ContentEvidenceReference, RuledTaskExclusion
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref


class ReverificationDeferral(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    reason: Literal["awaiting-ruled-subset-publication"] = "awaiting-ruled-subset-publication"
    current_input: ActorCensusInput
    required_exclusions: tuple[RuledTaskExclusion, ...] = Field(min_length=1)
    publication_job: str = Field(min_length=1)
    ruling: ContentEvidenceReference


class ReverificationDeferrals(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-reverification-deferrals-v1"] = "atlas-reverification-deferrals-v1"
    sources: tuple[ReverificationDeferral, ...] = Field(min_length=1)


def read_deferrals(reference: ArtifactRef) -> dict[str, ReverificationDeferral]:
    """Read the pinned request and each source's explicit coordinator ruling."""
    request = ReverificationDeferrals.model_validate(read_ref(reference))
    result = {}
    for source in request.sources:
        if source.source_id in result:
            raise ValueError("A re-verification deferral repeats a source")
        ruling = read_ref(ArtifactRef.model_validate(source.ruling.model_dump()))
        if (
            ruling["decision"] != "staged-reverification"
            or source.source_id not in ruling["sources"]
            or source.publication_job != ruling["publication_job"]
            or not ruling["coordinator_message_id"]
        ):
            raise ValueError("Deferral differs from its pinned staged re-verification ruling")
        result[source.source_id] = source
    return result


def validated_deferrals(
    reference: ArtifactRef | None, report: dict, evidence: dict
) -> dict[str, ReverificationDeferral]:
    """Allow only the cited source's measured unpublished row and exact current input."""
    if reference is None:
        return {}
    result = read_deferrals(reference)
    for source in result.values():
        checks = {(row["check"], row["state"]) for row in report["checks"] if row["source_id"] == source.source_id}
        if not {("grader", "REVERIFICATION_REQUIRED"), ("task-exclusions", "UNAVAILABLE")}.issubset(checks):
            raise ValueError("Deferral needs a measured freshness trigger and unpublished ruled row")
        census = evidence["census"][source.source_id]["declaration"]["actor_census_input"]
        exclusions = tuple(
            RuledTaskExclusion.model_validate(row) for row in evidence["row_exclusions"][source.source_id]
        )
        if source.current_input != ActorCensusInput.model_validate(census) or source.required_exclusions != exclusions:
            raise ValueError("Deferral differs from the exact measured input or ruled row exclusions")
    return result
