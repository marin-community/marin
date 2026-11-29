# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry landed exclusion decisions without rewriting a frozen re-verification plan."""

from typing import Literal

from finestore.rl.curation import ActorCensusInput
from finestore.rl.status_taxonomy import ExclusionClaim
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan


class ControlScopeExclusion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    status: Literal["Excluded"] = "Excluded"
    current_input: ActorCensusInput
    claims: tuple[ExclusionClaim, ...] = Field(min_length=1)


def validate_scope_exclusions(plan: ReverificationPlan, records: dict) -> dict[str, ControlScopeExclusion]:
    """An exclusion never exempts another source, population or frozen control panel."""
    planned = {source.source_id: source for source in plan.sources if source.mode == "controls"}
    result = {}
    for source_id, raw in records.items():
        decision = ControlScopeExclusion.model_validate(raw)
        if (
            source_id not in planned
            or decision.source_id != source_id
            or decision.current_input != ActorCensusInput.model_validate(planned[source_id].current_input)
        ):
            raise ValueError("Control scope exclusion belongs to another frozen population")
        result[source_id] = decision
    return result


def current_scope_exclusions(plan: ReverificationPlan, declarations: dict[str, dict]) -> dict[str, dict]:
    """Snapshot only canonical Excluded decisions from the landed submission checkout."""
    excluded = {}
    for source in plan.sources:
        if source.mode != "controls":
            continue
        current = declarations[source.source_id]
        if current["status"] == "Available":
            continue
        if current["status"] != "Excluded":
            raise ValueError(f"Control source lifecycle changed; derive a new plan: {source.source_id}")
        excluded[source.source_id] = {
            "source_id": source.source_id,
            "status": current["status"],
            "current_input": current["actor_census_input"],
            "claims": current["exclusion_claims"],
        }
    return {
        source_id: decision.model_dump(mode="json")
        for source_id, decision in validate_scope_exclusions(plan, excluded).items()
    }
