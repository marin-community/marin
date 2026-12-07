# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive explicit drift bindings from sealed census and retention receipts."""

import argparse
import hashlib
import json
from pathlib import Path

from finestore.rl.curation import ActorCensusInput
from finestore.rl.status_taxonomy import ExclusionEvidence, ExclusionEvidenceKind
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.fingerprints import callable_identity

from experiments.post_training.task_curation.datasets.oracle_admitted_releases import oracle_admitted_release_receipts
from experiments.post_training.task_curation.datasets.retained_releases import retained_release_receipts
from experiments.post_training.task_curation.evaluation import EvalDataset
from experiments.post_training.task_curation.grader_drift import head_revision
from experiments.post_training.task_curation.lexical_artifacts import population_for_census
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.release_stages.atlas_drift import DriftEvidence, RecipeBinding
from experiments.post_training.task_curation.release_stages.census import declared_binding
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_catalog import read_qualifications
from experiments.post_training.task_curation.release_stages.qualification_freshness import (
    measure_qualification_freshness,
    replay_frozen_digests,
)
from experiments.post_training.task_curation.release_stages.recipe_identity import recipe_identity
from experiments.post_training.task_curation.release_stages.reverification_admission import admitted_qualification
from experiments.post_training.task_curation.release_stages.reverification_plan import git_value
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.sources import all_sources, configured_sources
from infra.marina.apps.rl_data_catalog.server.source_counts import SourceCountEvidence, SourceCounts


def current_count_evidence(
    inputs: dict[str, ActorCensusInput | None], previous: dict[str, SourceCountEvidence]
) -> dict[str, SourceCountEvidence]:
    """Select a ruled subset's full current scan instead of its parent's stale counts."""
    counts = dict(previous)
    for source_id, receipt in oracle_admitted_release_receipts().items():
        if receipt.ruled_subset is None or inputs.get(source_id) is None:
            continue
        measured = receipt.ruled_subset.count_evidence
        if measured.input != inputs[source_id]:
            raise ValueError(f"Ruled subset count evidence differs from the selected actor input: {source_id}")
        counts[source_id] = measured
    return counts


def callable_recipe(source: RlDataSource) -> tuple[str, str]:
    """Resolve the maintained converter definition independently of dataset files."""
    config = source.config
    if isinstance(config, EvalDataset):
        function = config.recipe.convert
    elif isinstance(config, CurationRecipe):
        function = config.convert
    else:
        function = source.pipeline
    if function is None:
        raise ValueError(f"No recipe callable is registered: {source.info.id}")
    identity = callable_identity(function)
    while "function" in identity:
        identity = identity["function"]
    return identity["module"], identity["name"]


def derive_drift_bindings(
    sources: dict[str, RlDataSource],
    repo_root: Path,
    *,
    census_ref: ArtifactRef | None = None,
    qualification_ref: ArtifactRef | None = None,
) -> DriftEvidence:
    """Backfill metadata bindings with exact receipt provenance; read no task payloads."""
    configured = {source.info.id: source for source in configured_sources()}
    retained = retained_release_receipts()
    census = {}
    cached_evidence = read_ref(census_ref) if census_ref is not None else {}
    sealed_census = cached_evidence.get("census", {})
    recipes = {}
    current_revision = head_revision(repo_root)
    qualifications = {}
    pointer = repo_root / "experiments/post_training/task_curation/release_stages/definition_qualifications.ref.json"
    if qualification_ref is None and pointer.is_file():
        qualification_ref = ArtifactRef.model_validate_json(pointer.read_text())
    qualified, planned, recipe_names, measured_demotions, frozen_replays, owners = {}, {}, {}, {}, {}, {}
    row_exclusions, deferred, resolutions, unresolved = {}, {}, {}, {}
    admission_owners: dict[str, ArtifactRef] = {}
    if qualification_ref is not None:
        collection = read_qualifications(qualification_ref)
        unresolved = {
            source_id: ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT, message=detail, uri=reference.uri, sha256=reference.sha256
            )
            for source_id, (reference, detail) in collection.unavailable.items()
        }
        row_exclusions = collection.row_exclusions
        deferred = dict(collection.deferrals)
        resolutions = collection.deferral_resolutions
        owners = collection.owners
        by_id = {source.info.id: source for source in sources.values()}
        for entry in collection.passes:
            local_recipes = read_ref(entry.plan.bindings)["census"]
            importers = {}
            for frozen in entry.plan.sources:
                current = by_id.get(frozen.source_id)
                if current is None or current.pipeline is None:
                    current = configured.get(frozen.source_id)
                if current is not None and current.pipeline is not None:
                    importer = callable_identity(current.pipeline)
                    while "function" in importer:
                        importer = importer["function"]
                    importers[frozen.source_id] = importer
            replays = replay_frozen_digests(repo_root, entry.index.plan, entry.plan, local_recipes, importers)
            for frozen in entry.plan.sources:
                source_id = frozen.source_id
                carried = collection.admissions.get(source_id)
                if carried is not None and (
                    carried.plan != entry.index.plan or source_id not in entry.index.unavailable
                ):
                    carried = None
                if owners.get(source_id) is not entry and carried is None:
                    continue
                planned[source_id] = frozen
                recipe_names[source_id] = local_recipes[source_id]
                if source_id in entry.index.qualified:
                    qualified[source_id] = entry.index.qualified[source_id]
                if carried is not None:
                    qualified[source_id] = admitted_qualification(carried)
                    admission_owners[source_id] = entry.reference
                if source_id in replays:
                    frozen_replays[source_id] = replays[source_id]
            for source_id, claims in entry.index.demotions.items():
                if owners.get(source_id) is entry:
                    measured_demotions[source_id] = claims
    unavailable = {}
    reverification_demotions = {}
    for source in sources.values():
        if source.status.value not in {"Available", "Deprecated"}:
            continue
        source_id = source.info.id
        try:
            declaration = source.declaration
            binding = declared_binding(declaration, source_id)
            cached = sealed_census.get(source_id)
            if cached is not None and cached["declaration"] == declaration.model_dump(mode="json"):
                census[source_id] = dict(cached)
            else:
                population = population_for_census(binding.evidence_url, source_id)
                raw = StoragePath(binding.evidence_url).read_bytes()
                census[source_id] = {
                    "declaration": declaration.model_dump(mode="json"),
                    "inventory": {
                        "retained_tasks": population.task_count,
                        "task_specs_sha256": population.task_specs_sha256,
                    },
                    "population": population.result_payload(),
                    "derived_from": {"uri": binding.evidence_url, "sha256": hashlib.sha256(raw).hexdigest()},
                }
            if declaration.no_oracle_static_retention is not None:
                static = declaration.no_oracle_static_retention
                census[source_id]["static_retention_binding"] = {
                    "evidence": static.model_dump(mode="json"),
                    "derived_from": static.oracle_filter.model_dump(mode="json"),
                }
            lineage = retained.get(source_id)
            recipe_revision = binding.converter_revision
            original = configured.get(source_id, source)
            if lineage is not None and lineage.actor.input == binding:
                recipe_revision = lineage.publication.plan.converter_revision
                census[source_id]["retained_lineage"] = lineage.model_dump(mode="json")
            module, symbol = callable_recipe(original)
            if (
                source_id in measured_demotions
                and source_id in planned
                and planned[source_id].current_input == binding.model_dump(mode="json")
            ):
                reverification_demotions[source_id] = measured_demotions[source_id]
            qualification = qualified.get(source_id)
            if qualification is not None and qualification.current_input == binding:
                assert qualification_ref is not None
                index_ref = owners[source_id].reference if source_id in owners else admission_owners[source_id]
                qualifications[source_id] = measure_qualification_freshness(
                    repo_root,
                    source,
                    original,
                    planned[source_id],
                    recipe_names[source_id]["recipe_definition"],
                    index_ref,
                    qualification.comparison,
                    current_revision,
                    frozen_replays.get(source_id),
                    catalog=None if index_ref == qualification_ref else qualification_ref,
                )
                recipe_revision = qualification.definition.revision
            fresh = qualifications.get(source_id)
            if (
                source_id in deferred
                and resolutions.get(source_id) == owners[source_id].reference
                and ((fresh is not None and fresh.unchanged) or source_id in reverification_demotions)
            ):
                deferred.pop(source_id)
            recipes[source_id] = RecipeBinding(
                actor_converter_revision=binding.converter_revision,
                identity=recipe_identity(repo_root, module, symbol, recipe_revision, current_revision),
            )
            census[source_id]["recipe_revision"] = recipe_revision
            census[source_id]["recipe_definition"] = {"module": module, "symbol": symbol}
        except (ValueError, OSError) as error:
            unavailable[source_id] = str(error)
    digest = hashlib.sha256(json.dumps(census, sort_keys=True).encode()).hexdigest()
    return DriftEvidence(
        census=census,
        recipes=recipes,
        current_revision=current_revision,
        current_tree_sha=git_value(repo_root, "rev-parse", "HEAD^{tree}"),
        census_uri="derived-from-sealed-census-receipts",
        census_sha256=digest,
        unavailable=unavailable,
        counts=current_count_evidence(
            {source.info.id: source.info.actor_census_input for source in sources.values()},
            {key: SourceCountEvidence.model_validate(value) for key, value in cached_evidence.get("counts", {}).items()},
        ),
        qualifications=qualifications,
        qualification_index=qualification_ref,
        reverification_demotions=reverification_demotions,
        row_exclusions=row_exclusions,
        deferred_reverifications=deferred,
        reverification_unavailable=unresolved,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True, help="Digest-bound published source-counts reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--census-ref", type=Path, help="Reuse digest-bound derived census metadata; recipe comparison remains fresh"
    )
    args = parser.parse_args()
    configure_coreweave_s3()
    counts = SourceCounts.model_validate(read_ref(ArtifactRef.model_validate_json(args.counts.read_text())))
    census_ref = ArtifactRef.model_validate_json(args.census_ref.read_text()) if args.census_ref else None
    sources = all_sources()
    evidence = derive_drift_bindings(sources, Path(__file__).resolve().parents[4], census_ref=census_ref)
    evidence = evidence.model_copy(
        update={
            "counts": current_count_evidence(
                {source.info.id: source.info.actor_census_input for source in sources.values()},
                {row.source_id: row for row in counts.sources},
            )
        }
    )
    args.output.write_text(evidence.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
