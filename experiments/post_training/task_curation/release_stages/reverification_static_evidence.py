# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a static qualification route without importing job submission."""

from finestore.rl.curation import ActorCensusInput, NoOracleStaticRetentionEvidence
from pydantic import BaseModel, ConfigDict
from taskcompendium.models import DockerBuildExecution
from taskcompendium.pipeline.static_retention import NoOracleSourceContext

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification_plan import SourceReverification
from experiments.post_training.task_curation.release_stages.reverification_static_producer import (
    DerivedStaticRoute,
    derived_static_summary,
)


class StaticRouteRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: ArtifactRef
    preparation: ArtifactRef
    source_id: str
    summary: ArtifactRef


def qualification_route(source: SourceReverification, summary: dict) -> str:
    """A route is usable only when the original producer binds the exact qualification filter."""
    if summary.get("kind") == "atlas-static-route-derived-from-ingest-v1":
        summary = derived_static_summary(source, DerivedStaticRoute.model_validate(summary))
    binding = NoOracleStaticRetentionEvidence.model_validate(source.declaration.get("no_oracle_static_retention"))
    if (
        source.mode != "static"
        or source.oracle_filter is None
        or ArtifactRef.model_validate(binding.oracle_filter.model_dump(mode="json")) != source.oracle_filter
        or binding.current_input != ActorCensusInput.model_validate(source.current_input)
    ):
        raise ValueError("Static route proof belongs to another source, population or qualification")
    return static_summary_route(source.declaration, summary)


def static_summary_route(declaration: dict, summary: dict) -> str:
    """Resolve only an explicit route bound to the exact full static qualification."""
    binding = NoOracleStaticRetentionEvidence.model_validate(declaration.get("no_oracle_static_retention"))
    context = NoOracleSourceContext.model_validate(summary["source"])
    if (
        summary["oracle_filter_sha256"] != binding.oracle_filter.sha256
        or context.source_id != declaration["id"]
        or binding.source_id != declaration["id"]
        or context.current_input != binding.current_input
        or binding.current_input != ActorCensusInput.model_validate(declaration["actor_census_input"])
        or context.source_release != binding.source_release
        or context.input_cohort_sha256 != binding.retained_cohort.sha256
        or context.policy.sha256 != binding.policy_sha256
        or context.intended_use != binding.intended_use
        or summary["static_retained_count"] != binding.static_retained_count
    ):
        raise ValueError("Static route proof belongs to another source, population or qualification")
    return DockerBuildExecution(summary["docker_build_execution"]).value
