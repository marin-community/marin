# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare executed qualification seals with the tree the next build executes."""

from pathlib import Path

from taskcompendium.pipeline.fingerprints import callable_identity

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_types import QualificationFreshness
from experiments.post_training.task_curation.release_stages.reverification_index import (
    ReverificationIndex,
    collect_index,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
    definition_digest,
    frozen_source_recipe,
)
from experiments.post_training.task_curation.source import RlDataSource


def read_qualifications(reference: ArtifactRef) -> tuple[ReverificationIndex, ReverificationPlan]:
    """Recompute the complete index; an unavailable or forged pass cannot become a baseline."""
    index = ReverificationIndex.model_validate(read_ref(reference))
    if index.blocked or collect_index(index.plan, index.preparation, index.controls, index.corrections) != index:
        raise ValueError("Definition qualifications are blocked or differ from their paired evidence")
    return index, ReverificationPlan.model_validate(read_ref(index.plan))


def measure_qualification_freshness(
    repo: Path,
    source: RlDataSource,
    original: RlDataSource,
    planned: SourceReverification,
    recipe_name: dict,
    index_ref: ArtifactRef,
    comparison: ArtifactRef,
    current_revision: str,
) -> QualificationFreshness:
    """Preserve the original seal while comparing executable code and current configuration."""
    importer = callable_identity(source.pipeline)
    while "function" in importer:
        importer = importer["function"]
    keywords = {
        "qualification": True,
        "importer": importer,
        "configuration": planned.recipe,
    }
    baseline = planned.current_definition
    original_digest = definition_digest(
        repo, baseline.revision, recipe_name["module"], recipe_name["symbol"], planned.mode, **keywords
    )
    if original_digest != baseline.definition_sha256:
        raise ValueError("Cannot reconstruct the sealed executable definition from its frozen recipe and importer")
    sealed = definition_digest(
        repo,
        baseline.revision,
        recipe_name["module"],
        recipe_name["symbol"],
        planned.mode,
        runtime_code_only=True,
        **keywords,
    )
    keywords["configuration"] = frozen_source_recipe(source, original.config)
    current = definition_digest(
        repo,
        current_revision,
        recipe_name["module"],
        recipe_name["symbol"],
        planned.mode,
        runtime_code_only=True,
        **keywords,
    )
    return QualificationFreshness(
        qualification_index=index_ref,
        comparison=comparison,
        current_input=planned.current_input,
        qualified_revision=baseline.revision,
        current_revision=current_revision,
        qualified_executable_sha256=sealed,
        current_executable_sha256=current,
    )
