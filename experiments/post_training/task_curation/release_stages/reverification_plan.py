# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze metadata-only re-verification requests before any regional source work."""

import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from finestore.rl.status_taxonomy import ExclusionClaim
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.pipeline.fingerprints import callable_identity

from experiments.post_training.task_curation.evaluation import EvalDataset
from experiments.post_training.task_curation.pipeline import CurationRecipe, environment_requirements, planned_lock_url
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.release_stages.definition_process import freeze_value
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.recipe_identity import definition_fingerprints
from experiments.post_training.task_curation.release_stages.reverification import FrozenDefinition
from experiments.post_training.task_curation.release_stages.reverification_deferral import (
    ReverificationDeferral,
    validated_deferrals,
)
from experiments.post_training.task_curation.retained_release import RetainedCohort
from experiments.post_training.task_curation.sources import all_sources, configured_sources


class SourceReverification(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    mode: Literal["static", "controls"]
    declaration: dict
    population: dict
    current_input: dict
    recipe: dict
    old_definition: FrozenDefinition
    current_definition: FrozenDefinition
    static_audit: ArtifactRef | None = None
    oracle_filter: ArtifactRef | None = None
    static_route: ArtifactRef | None = Field(default=None, exclude_if=lambda value: value is None)


class ReverificationPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-reverification-plan-v1"] = "atlas-definition-reverification-plan-v1"
    triggers: ArtifactRef
    bindings: ArtifactRef
    current_revision: str
    current_tree_sha: str
    artifact_root: str
    cluster: str
    prepare_job: str
    controls_job: str
    controls_concurrency: int = Field(ge=1, le=64)
    sources: tuple[SourceReverification, ...]
    unavailable: dict[str, str]
    pending: tuple[str, ...]
    out_of_scope: tuple[str, ...]
    known_demotions: dict[str, tuple[ExclusionClaim, ...]] = Field(default_factory=dict)
    deferred: dict[str, ReverificationDeferral] = Field(default_factory=dict, exclude_if=lambda value: not value)


def git_value(repo: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=repo, check=True, text=True, capture_output=True).stdout.strip()


def definition_digest(
    repo: Path,
    revision: str,
    module: str,
    symbol: str,
    mode: str,
    *,
    qualification: bool,
    importer: dict | None = None,
    configuration: dict | None = None,
    runtime_code_only: bool = False,
    physical_controls: bool = False,
    runtime_dependencies_sha256: str | None = None,
) -> str:
    """Hash the executable recipe and the actual qualification code, excluding narrative edits."""
    return definition_digest_with_reader(
        repo,
        revision,
        module,
        symbol,
        mode,
        reader=lambda root, commit, package, name: dict(definition_fingerprints(root, commit, package, name)[0]),
        qualification=qualification,
        importer=importer,
        configuration=configuration,
        runtime_code_only=runtime_code_only,
        physical_controls=physical_controls,
        runtime_dependencies_sha256=runtime_dependencies_sha256,
    )


def definition_digest_with_reader(
    repo: Path,
    revision: str,
    module: str,
    symbol: str,
    mode: str,
    *,
    reader: Callable[[Path, str, str, str], dict[str, str]],
    qualification: bool,
    importer: dict | None = None,
    configuration: dict | None = None,
    runtime_code_only: bool = False,
    physical_controls: bool = False,
    runtime_dependencies_sha256: str | None = None,
) -> str:
    """Extend reader-owned definitions; original-order replay supplies its own isolated mutable cache."""
    definitions = reader(repo, revision, module, symbol)
    roots = (
        [] if physical_controls else [("experiments.post_training.task_curation.calibration_inventory", "task_blockers")]
    )
    if mode == "controls" and not physical_controls:
        roots.append(("taskcompendium.pipeline.controls", "run_controls"))
        roots.append(("experiments.post_training.task_curation.ingest_stages.backend", "sampled_task_controls"))
    if qualification:
        if importer is not None:
            roots.append((importer["module"], importer["name"]))
        pending = [configuration] if configuration is not None else []
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if value.get("kind") == "function":
                    roots.append((value["module"], value["name"]))
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        for dependency, name in roots:
            measured = reader(repo, revision, dependency, name)
            definitions.update(measured)
        if mode == "controls":
            runtime_paths = (
                (
                    "vendor/harbor/src",
                    "vendor/harbor/scripts",
                    "vendor/harbor/benchmarks",
                    *(
                        ("vendor/harbor/pyproject.toml", "vendor/harbor/uv.lock")
                        if runtime_dependencies_sha256 is None
                        else ()
                    ),
                )
                if runtime_code_only
                else ("vendor/harbor",)
            )
            runtime = subprocess.run(
                ["git", "ls-tree", "-r", revision, "--", *runtime_paths], cwd=repo, check=True, capture_output=True
            ).stdout
            definitions["runtime:harbor"] = hashlib.sha256(runtime).hexdigest()
        if configuration is not None:
            definitions["configuration"] = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        dependencies = subprocess.run(
            ["git", "show", f"{revision}:uv.lock"], cwd=repo, check=True, capture_output=True
        ).stdout
        if runtime_dependencies_sha256 is None:
            definitions["dependencies:uv.lock"] = hashlib.sha256(dependencies).hexdigest()
        else:
            definitions["dependencies:executed-runtime"] = runtime_dependencies_sha256
    return hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()


def code_archive(repo: Path, revision: str, root: str, *, write: bool) -> ArtifactRef:
    """Stage code only; task populations are never read by this host operation."""
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", "--format=tar.gz", revision], cwd=repo, stdout=archive, check=True)
        archive.seek(0)
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
        reference = ArtifactRef(uri=f"{root}/code/{revision}.tar.gz", sha256=digest)
        if write:
            target = StoragePath(reference.uri)
            if target.exists():
                with target.open("rb") as existing:
                    if hashlib.file_digest(existing, "sha256").hexdigest() != digest:
                        raise ValueError("Frozen definition archive exists with different bytes")
            else:
                archive.seek(0)
                with target.open("wb", auto_mkdir=True) as output:
                    while block := archive.read(1024 * 1024):
                        output.write(block)
        return reference


def frozen_source_recipe(source, original_config) -> dict:
    """Freeze the actual build adapter and its registered callbacks without reading task rows."""
    configured = source.config
    recipe = configured.recipe if isinstance(configured, EvalDataset) else configured
    original_recipe = original_config.recipe if isinstance(original_config, EvalDataset) else original_config
    imported = isinstance(configured, (PrebuiltCohort, RetainedCohort))
    if not imported and not isinstance(recipe, CurationRecipe):
        raise ValueError("The registered source has no maintained row-conversion or immutable TaskSpec import")
    grader = None
    if isinstance(recipe, CurationRecipe) and recipe.grader is not None:
        if recipe.grader.image is not None:
            grader = environment_requirements(recipe.grader)
        else:
            grader = EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=planned_lock_url(recipe.grader)
            )
    if imported:
        frozen = {
            "adapter": "task-spec-import",
            "convert": None,
            "source": None,
            "inputs": {},
            "grader_environment": freeze_value(None),
            "controls": freeze_value(original_recipe.controls if isinstance(original_recipe, CurationRecipe) else None),
        }
    else:
        frozen = {
            "adapter": "raw-row",
            "convert": freeze_value(recipe.convert),
            "source": freeze_value(recipe.source),
            "inputs": {name: freeze_value(value) for name, value in recipe.inputs.items()},
            "grader_environment": freeze_value(grader),
            "controls": freeze_value(recipe.controls),
        }
    return frozen


@dataclass(frozen=True)
class QualificationPopulation:
    mode: Literal["static", "controls"]
    current_input: dict
    static_audit: ArtifactRef | None


def qualification_population(declaration: dict, counts: dict | None) -> QualificationPopulation:
    """Select count evidence only at the declaration's exact current actor input.

    A source first in this release (no published counts row yet) qualifies through
    either an explicit static-retention declaration or its own sealed oracle-admission
    filtration: the receipt's conservation law (admitted + typed exclusions = the
    original population, all admitted rows oracle-passing with graded noop controls)
    is the population's qualification, and the actor input binding is the exact-pin
    check. Coordinator ruling 2026-12-01 (option a): the sealed
    census/backend-oracle/sample-QC receipts stand in for the counts row until the
    release's own census publishes one.
    """
    current = declaration["actor_census_input"]
    if counts is not None and counts["input"] == current:
        audit = counts.get("static_audit")
        return QualificationPopulation(
            "controls" if counts["oracle_tasks"] else "static",
            current,
            ArtifactRef.model_validate(audit) if audit is not None else None,
        )
    static = declaration.get("no_oracle_static_retention")
    if static is not None and static["current_input"] == current:
        return QualificationPopulation(
            "controls" if static["retained_count"] - static["static_retained_count"] else "static", current, None
        )
    admission = declaration.get("oracle_filtration")
    if (
        admission is not None
        and (
            current["dataset_id"],
            current["dataset_revision"],
            current["measured_tasks"],
        )
        == (
            admission["filtered_release"]["repo"],
            admission["filtered_release"]["revision"],
            admission["admitted_count"],
        )
        and admission["original_count"] == admission["admitted_count"] + sum(admission["exclusion_counts"].values())
    ):
        # The sealed oracle admission is its own qualification: every admitted row
        # passed its original oracle with a graded noop control (the receipt's
        # conservation law re-checked here from the declaration's frozen copy).
        return QualificationPopulation("controls", current, None)
    raise ValueError("Source lacks current-input counts or explicit static-retention qualification")


def prior_route_correction(source_id: str, evidence: dict, current_input: dict) -> dict | None:
    """Read the prior qualification's sealed route correction for this exact current input."""
    prior = evidence.get("qualifications", {}).get(source_id)
    if prior is None or prior["current_input"] != current_input:
        return None
    comparison = read_ref(ArtifactRef.model_validate(prior["comparison"]))
    if comparison.get("kind") != "atlas-static-route-correction-v1":
        return None
    if comparison["comparison"]["source_id"] != source_id or comparison["current_input"] != current_input:
        raise ValueError("Prior static route correction belongs to another current input")
    return comparison


def static_route_reference(
    source_id: str, evidence: dict, oracle_filter: dict | None, current_input: dict
) -> ArtifactRef | None:
    """Freeze an existing corrected route or the original producer's persisted summary."""
    correction = prior_route_correction(source_id, evidence, current_input)
    if correction is not None:
        return ArtifactRef.model_validate(correction["route_proof"])
    if oracle_filter is not None:
        path = StoragePath(oracle_filter["uri"]).parent / "static-retention.json"
        if path.scheme in (None, "file", "s3", "gs") and path.exists():
            with path.open("rb") as stream:
                raw = stream.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("Static route summary exceeds its bounded metadata size")
            # Pre-route summaries record no build route; they carry no route proof (recorded_static_route).
            if "docker_build_execution" not in json.loads(raw):
                return None
            return ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())
    return None


def prepare_plan(
    repo: Path,
    *,
    triggers: ArtifactRef,
    bindings: ArtifactRef,
    artifact_root: str,
    cluster: str,
    prepare_job: str,
    controls_job: str,
    write: bool,
    deferral_ref: ArtifactRef | None = None,
) -> ReverificationPlan:
    """Resolve exact current declarations and registered raw converters, without task payloads."""
    report = read_ref(triggers)["drift"]
    evidence = read_ref(bindings)
    deferred = validated_deferrals(deferral_ref, report, evidence)
    current_revision = git_value(repo, "rev-parse", "HEAD")
    tree = git_value(repo, "rev-parse", "HEAD^{tree}")
    declared = {source.info.id: source for source in all_sources().values()}
    original = {source.info.id: source for source in configured_sources()}
    requested = sorted({row["source_id"] for row in report["checks"] if row["state"] == "REVERIFICATION_REQUIRED"})
    pending = set(report["pending"])
    demotions = {}
    for check in report["checks"]:
        if check["state"] == "DRIFT":
            demotions.setdefault(check["source_id"], []).append(
                ExclusionClaim(reason=check["reason"], evidence=check["evidence"])
            )
    unavailable, out_of_scope, selected = {}, [], []
    archives = {}
    for source_id in list(demotions):
        source = declared.get(source_id)
        if source is None or source.status.value != "Available":
            out_of_scope.append(source_id)
            del demotions[source_id]
            continue
        current = source.declaration.model_dump(mode="json")
        previous = evidence["census"].get(source_id, {}).get("declaration", {})
        if any(
            current.get(key) != previous.get(key)
            for key in ("dataset_id", "dataset_revision", "pipeline", "actor_census_input")
        ):
            unavailable[source_id] = "Current declaration moved since the measured demotion; fresh evidence is required"
            del demotions[source_id]

    def definition(revision, recipe, mode, *, qualification, importer=None, configuration=None):
        revision = git_value(repo, "rev-parse", f"{revision}^{{commit}}")
        if revision not in archives:
            archives[revision] = code_archive(repo, revision, artifact_root, write=write)
        return FrozenDefinition(
            revision=revision,
            tree_sha=git_value(repo, "rev-parse", f"{revision}^{{tree}}"),
            definition_sha256=definition_digest(
                repo,
                revision,
                recipe["module"],
                recipe["symbol"],
                mode,
                qualification=qualification,
                importer=importer,
                configuration=configuration,
            ),
            code=archives[revision],
            scope="recipe-and-qualification" if qualification else "recipe",
        )

    for source_id in requested:
        if source_id in deferred:
            continue
        if source_id in pending:
            continue
        if source_id in unavailable:
            continue
        if source_id in demotions:
            continue
        try:
            source = declared[source_id]
            if source.status.value != "Available":
                out_of_scope.append(source_id)
                continue
            facts = evidence["census"][source_id]
            declaration = source.declaration.model_dump(mode="json")
            for key in ("dataset_id", "dataset_revision", "pipeline", "actor_census_input"):
                if declaration.get(key) != facts["declaration"].get(key):
                    raise ValueError("Current declaration moved since the exact sealed-input binding")
            population = qualification_population(declaration, evidence["counts"].get(source_id))
            mode, current_input, static_audit = population.mode, population.current_input, population.static_audit
            frozen = frozen_source_recipe(source, original.get(source_id, source).config)
            recipe_name = facts["recipe_definition"]
            importer = callable_identity(source.pipeline)
            while "function" in importer:
                importer = importer["function"]
            correction = prior_route_correction(source_id, evidence, current_input) if mode == "static" else None
            # A corrected route binds the archived producer that measured its sealed evidence,
            # down to its staged code archive; the census recipe_revision instead names the
            # later pass's tip, so freeze the correction's sealed old definition verbatim.
            old = (
                FrozenDefinition.model_validate(correction["comparison"]["old_definition"])
                if correction is not None
                else definition(facts["recipe_revision"], recipe_name, mode, qualification=False)
            )
            current = definition(
                current_revision, recipe_name, mode, qualification=True, importer=importer, configuration=frozen
            )
            filtration = declaration.get("oracle_filtration") or declaration.get("no_oracle_static_retention") or {}
            filter_ref = filtration.get("oracle_filter")
            selected.append(
                SourceReverification(
                    source_id=source_id,
                    mode=mode,
                    declaration=declaration,
                    population=facts["population"],
                    current_input=current_input,
                    recipe=frozen,
                    old_definition=old,
                    current_definition=current,
                    static_audit=static_audit,
                    oracle_filter=filter_ref,
                    static_route=(
                        static_route_reference(source_id, evidence, filter_ref, current_input)
                        if mode == "static"
                        else None
                    ),
                )
            )
        except (KeyError, ValueError, TypeError, AttributeError, OSError, subprocess.CalledProcessError) as error:
            unavailable[source_id] = f"{type(error).__name__}: {error}"
    plan = ReverificationPlan(
        triggers=triggers,
        bindings=bindings,
        current_revision=current_revision,
        current_tree_sha=tree,
        artifact_root=artifact_root,
        cluster=cluster,
        prepare_job=prepare_job,
        controls_job=controls_job,
        controls_concurrency=32,
        sources=tuple(selected),
        unavailable=unavailable,
        pending=tuple(sorted(pending.intersection(requested))),
        out_of_scope=tuple(sorted(out_of_scope)),
        known_demotions={key: tuple(value) for key, value in demotions.items()},
        deferred=deferred,
    )
    return plan
