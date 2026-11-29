# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare executed qualification seals with the tree the next build executes."""

import json
from pathlib import Path

from taskcompendium.pipeline.fingerprints import callable_identity

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_physical import physical_proofs
from experiments.post_training.task_curation.release_stages.qualification_types import (
    FrozenDigestReplay,
    QualificationFreshness,
)
from experiments.post_training.task_curation.release_stages.recipe_identity import definition_fingerprints
from experiments.post_training.task_curation.release_stages.reverification_index import (
    ReverificationIndex,
    collect_index,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
    definition_digest,
    definition_digest_with_reader,
    frozen_source_recipe,
)
from experiments.post_training.task_curation.release_stages.runtime_closure import closure_delta, runtime_closure
from experiments.post_training.task_curation.source import RlDataSource


def read_qualifications(reference: ArtifactRef) -> tuple[ReverificationIndex, ReverificationPlan]:
    """Recompute the complete index; an unavailable or forged pass cannot become a baseline."""
    index = ReverificationIndex.model_validate(read_ref(reference))
    if index.blocked or collect_index(index.plan, index.preparation, index.controls, index.corrections) != index:
        raise ValueError("Definition qualifications are blocked or differ from their paired evidence")
    return index, ReverificationPlan.model_validate(read_ref(index.plan))


def replay_frozen_digests(
    repo: Path, plan_ref: ArtifactRef, plan: ReverificationPlan, recipe_names: dict, importers: dict[str, dict]
) -> dict[str, FrozenDigestReplay]:
    """Verify historical order-dependent seals without changing the shared fingerprint cache."""
    if ReverificationPlan.model_validate(read_ref(plan_ref)) != plan:
        raise ValueError("Frozen digest replay does not bind its immutable ordered plan")
    cache = {}

    def original_reader(root: Path, revision: str, module: str, symbol: str) -> dict[str, str]:
        key = (root, revision, module, symbol)
        if key not in cache:
            cache[key] = dict(definition_fingerprints(root, revision, module, symbol)[0])
        return cache[key]

    verified = {}
    for source in plan.sources:
        if source.source_id not in importers:
            continue
        recipe = recipe_names[source.source_id]["recipe_definition"]
        old = definition_digest_with_reader(
            repo,
            source.old_definition.revision,
            recipe["module"],
            recipe["symbol"],
            source.mode,
            reader=original_reader,
            qualification=False,
        )
        current = definition_digest_with_reader(
            repo,
            source.current_definition.revision,
            recipe["module"],
            recipe["symbol"],
            source.mode,
            reader=original_reader,
            qualification=True,
            importer=importers[source.source_id],
            configuration=source.recipe,
        )
        if old == source.old_definition.definition_sha256 and current == source.current_definition.definition_sha256:
            verified[source.source_id] = FrozenDigestReplay(
                plan=plan_ref,
                source_id=source.source_id,
                old_definition_sha256=old,
                current_definition_sha256=current,
            )
    return verified


def measure_qualification_freshness(
    repo: Path,
    source: RlDataSource,
    original: RlDataSource,
    planned: SourceReverification,
    recipe_name: dict,
    index_ref: ArtifactRef,
    comparison: ArtifactRef,
    current_revision: str,
    frozen_replay: FrozenDigestReplay | None = None,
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
    if original_digest != baseline.definition_sha256 and (
        frozen_replay is None
        or frozen_replay.source_id != planned.source_id
        or frozen_replay.old_definition_sha256 != planned.old_definition.definition_sha256
        or frozen_replay.current_definition_sha256 != baseline.definition_sha256
    ):
        raise ValueError("Cannot reconstruct the sealed executable definition from its frozen recipe and importer")
    executed = physical_proofs(repo, planned, comparison, current_revision) if planned.mode == "controls" else ()
    keywords["physical_controls"] = bool(executed)
    current_recipe = frozen_source_recipe(source, original.config)
    dependencies = closure_delta(
        runtime_closure(
            repo,
            baseline.revision,
            planned.mode,
            json.dumps(planned.recipe, sort_keys=True),
            executed[0].revision if executed else None,
        ),
        runtime_closure(repo, current_revision, planned.mode, json.dumps(current_recipe, sort_keys=True)),
    )
    keywords["runtime_dependencies_sha256"] = dependencies.digest(current=False)
    sealed = definition_digest(
        repo,
        baseline.revision,
        recipe_name["module"],
        recipe_name["symbol"],
        planned.mode,
        runtime_code_only=True,
        **keywords,
    )
    keywords["configuration"] = current_recipe
    keywords["runtime_dependencies_sha256"] = dependencies.digest(current=True)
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
        frozen_digest_replay=frozen_replay if original_digest != baseline.definition_sha256 else None,
        physical_proofs=executed,
        runtime_dependencies=dependencies,
    )
