# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry landed exclusion decisions without rewriting a frozen re-verification plan."""

from dataclasses import dataclass
from typing import Literal

from finestore.rl.curation import ActorCensusInput
from finestore.rl.status_taxonomy import ExclusionClaim
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan


@dataclass(frozen=True)
class ControlSourceSelection:
    source_ids: frozenset[str]
    carried_results: tuple[dict, ...]


def control_source_selection(
    plan: ReverificationPlan, preparation_ref: ArtifactRef, driver: dict, *, reader=read_ref
) -> ControlSourceSelection:
    """Narrow a retry while preserving every unselected source's prior result."""
    preparation = reader(preparation_ref)
    excluded = validate_scope_exclusions(plan, driver.get("scope_exclusions", {}))
    ready = {
        row["source_id"]
        for row in preparation["results"]
        if row["state"] == "CONTROLS_READY" and row["source_id"] not in excluded
    }
    selected = driver.get("source_selection")
    if selected is None:
        return ControlSourceSelection(frozenset(ready), ())
    if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(ready):
        raise ValueError("A narrow retry must name distinct prepared sources in its current execution scope")
    if driver.get("retry_of") is None:
        raise ValueError("A narrow source retry requires its exact prior control receipt")
    prior = reader(ArtifactRef.model_validate(driver["retry_of"]))
    if (
        prior["kind"] != "atlas-definition-physical-controls-v1"
        or prior["preparation"] != preparation_ref.model_dump(mode="json")
        or (prior["revision"], prior["tree_sha"]) != (plan.current_revision, plan.current_tree_sha)
        or prior["admission_blocked"] is not None
    ):
        raise ValueError("Narrow retry requires the same frozen preparation and resolved prior admission")
    carried = tuple(row for row in prior["results"] if row["source_id"] in ready - set(selected))
    if len(carried) != len({row["source_id"] for row in carried}) or {
        row["source_id"] for row in carried
    } != ready - set(selected):
        raise ValueError("Narrow retry would omit or repeat an unselected source result")
    return ControlSourceSelection(frozenset(selected), carried)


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


def current_scope_exclusions(
    plan: ReverificationPlan,
    declarations: dict[str, dict],
    prior_exclusions: dict | None = None,
    *,
    source_ids: tuple[str, ...] | None = None,
) -> dict[str, dict]:
    """Snapshot only canonical Excluded decisions from the landed submission checkout."""
    excluded = {}
    previous = validate_scope_exclusions(plan, prior_exclusions or {})
    for source in plan.sources:
        if source.mode != "controls":
            continue
        if source_ids is not None and source.source_id not in source_ids:
            continue
        current = declarations[source.source_id]
        if current["status"] == "Available":
            continue
        if current["status"] != "Excluded":
            raise ValueError(f"Control source lifecycle changed; derive a new plan: {source.source_id}")
        actor = current.get("actor_census_input")
        if actor is None:
            archived = previous.get(source.source_id)
            claims = tuple(ExclusionClaim.model_validate(row) for row in current.get("exclusion_claims") or ())
            if archived is None or any(claim not in claims for claim in archived.claims):
                raise ValueError(f"Metadata-only exclusion lacks its still-current archived ruling: {source.source_id}")
            # This is the original plan's input provenance, not a new actor
            # census for the source's current metadata-only declaration.
            excluded[source.source_id] = archived.model_dump(mode="json")
            continue
        excluded[source.source_id] = {
            "source_id": source.source_id,
            "status": current["status"],
            "current_input": actor,
            "claims": current["exclusion_claims"],
        }
    return {
        source_id: decision.model_dump(mode="json")
        for source_id, decision in validate_scope_exclusions(plan, excluded).items()
    }
