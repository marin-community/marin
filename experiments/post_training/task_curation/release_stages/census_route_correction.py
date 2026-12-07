# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-measure frozen populations under their sealed qualification build routes."""

import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from finestore.rl.curation import ActorCensusInput
from finestore.rl.status_taxonomy import PendingReason
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath
from shellbox.survey import production_checkers
from taskcompendium.backend_requirements import BackendSourceMap, BackendSurvey, RuntimeProfile
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import DockerBuildExecution, TaskSpec
from taskcompendium.pipeline.oracle_filter import has_oracle_solution

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.backend_capabilities import source_map
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.receipts import StageReceipt
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.release_stages import policy_recut
from experiments.post_training.task_curation.release_stages.census import (
    population_documents,
    static_build_route,
    static_task_blockers,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json
from experiments.post_training.task_curation.release_stages.qualification_physical import (
    observed_physical_pair,
    verify_driver_archive,
)
from experiments.post_training.task_curation.release_stages.reverification import (
    ComparisonState,
    DefinitionComparison,
    DefinitionProbe,
    DeterministicSample,
    ProbeState,
    compare_definitions,
    qualify_current_definition,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import code_archive, git_value
from experiments.post_training.task_curation.release_stages.reverification_static_producer import (
    PRODUCER_MODULE,
    DerivedStaticRoute,
    admission_static_summary,
)
from experiments.post_training.task_curation.static_retention import STATIC_REASONS


class SourceRouteCorrection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    declaration: dict
    census_result: dict
    backend: BackendSourceMap
    static_route: ArtifactRef | None = None
    controls_route: ArtifactRef | None = None


class RouteCorrectionInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-census-route-correction-inputs-v1"] = "atlas-census-route-correction-inputs-v1"
    plan: ArtifactRef
    census: ArtifactRef
    backend: ArtifactRef
    source_revision: str
    producer_revision: str
    producer_tree_sha: str
    cluster: str
    artifact_root: str
    sources: tuple[SourceRouteCorrection, ...] = Field(min_length=1)


def freeze_static_route(declaration: dict, revision: str, repo: Path, root: str) -> ArtifactRef | None:
    """Pin an existing summary or derive the exact sealed admission's producer argument."""
    binding = declaration.get("no_oracle_static_retention")
    if binding is None:
        return None
    summary_path = StoragePath(binding["oracle_filter"]["uri"]).parent / "static-retention.json"
    if summary_path.exists():
        with summary_path.open("rb") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Static route summary exceeds the metadata budget")
        summary = json.loads(raw)
        if "docker_build_execution" in summary:
            reference = ArtifactRef(uri=str(summary_path), sha256=hashlib.sha256(raw).hexdigest())
            static_build_route(declaration, reference)
            return reference
    relative = REGISTRATION_DIRECTORY.relative_to(repo) / (canonical_sha256(declaration["id"]) + ".json")
    pointer = subprocess.run(["git", "show", f"{revision}:{relative.as_posix()}"], cwd=repo, capture_output=True)
    if pointer.returncode != 0:
        return None
    registered = read_registry_document(RegistryReference.model_validate_json(pointer.stdout))
    admission = IngestAdmission.model_validate(registered[declaration["id"]])
    if (
        admission.retained.static_retention is None
        or admission.retained.static_retention.evidence.model_dump(mode="json") != binding
    ):
        raise ValueError("Frozen admission does not bind the complete static qualification")
    uri = binding["oracle_filter"]["uri"]
    if "/attempts/" not in uri:
        return None
    declare_root = uri.split("/attempts/", 1)[0]
    candidates = []
    for path in (StoragePath(declare_root) / "declare" / "*" / "receipt.json").glob():
        with path.open("rb") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Declare receipt exceeds the metadata budget")
        stage = StageReceipt.model_validate_json(raw)
        if stage.inputs.source_id == declaration["id"] and "admission" in stage.outputs:
            if IngestAdmission.model_validate(read_ref(stage.outputs["admission"])) == admission:
                candidates.append((ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest()), stage))
    if len(candidates) != 1:
        raise ValueError("Static route requires one exact sealed declare/admission receipt")
    reference, stage = candidates[0]
    producer = stage.inputs.source_revision
    text = subprocess.check_output(["git", "show", f"{producer}:{PRODUCER_MODULE}"], cwd=repo)
    proof = DerivedStaticRoute(
        stage=reference,
        admission=stage.outputs["admission"],
        producer_revision=producer,
        producer_tree_sha=git_value(repo, "rev-parse", f"{producer}^{{tree}}"),
        producer_code=code_archive(repo, producer, root, write=True),
        producer_module_sha256=hashlib.sha256(text).hexdigest(),
    )
    admission_static_summary(declaration, proof)
    return seal_json(
        str(StoragePath(root) / "routes" / f"{canonical_sha256(proof.model_dump(mode='json'))}.json"),
        proof.model_dump(mode="json"),
    )


def prepare_correction(
    plan_reference: ArtifactRef,
    source_ids: tuple[str, ...],
    controls: dict[str, ArtifactRef],
    *,
    repo: Path,
    cluster: str,
    root: str,
) -> RouteCorrectionInputs:
    """Freeze metadata from the approved cut, never from later declarations or live SQL."""
    plan = read_ref(plan_reference)
    policy = ArtifactRef.model_validate(plan["policy_recut"])
    declarations = policy_recut.payload(policy)
    census_graph = policy_recut.graph_proof(policy_recut.graph_reference(plan, "census"), "census", plan["release_id"])
    census_reference = ArtifactRef.model_validate(census_graph["receipt"])
    census = read_ref(census_reference)
    backend_graph = policy_recut.graph_proof(
        policy_recut.graph_reference(plan, "identity_backend_compose"), "identity_backend_compose", plan["release_id"]
    )
    backend_reference = ArtifactRef.model_validate(backend_graph["proof"]["documents"]["backend_map"])
    backend = BackendSurvey.model_validate(read_ref(backend_reference))
    rows = {row["source_id"]: row for row in census["results"]}
    backend_rows = {row.source_id: row for row in backend.sources}
    if (
        not source_ids
        or len(set(source_ids)) != len(source_ids)
        or set(source_ids) - declarations.keys()
        or controls.keys() - set(source_ids)
    ):
        raise ValueError("Route correction source scope differs from the frozen Available payload")
    sources = []
    for source_id in sorted(source_ids):
        declaration = declarations[source_id]
        control = controls.get(source_id)
        if control is not None:
            control_build_route(declaration, control)
        sources.append(
            SourceRouteCorrection(
                source_id=source_id,
                declaration=declaration,
                census_result=rows[source_id],
                backend=backend_rows[source_id],
                controls_route=control,
                static_route=(
                    freeze_static_route(declaration, plan["source_revision"], repo, root) if control is None else None
                ),
            )
        )
    return RouteCorrectionInputs(
        plan=plan_reference,
        census=census_reference,
        backend=backend_reference,
        source_revision=plan["source_revision"],
        producer_revision=git_value(repo, "rev-parse", "HEAD"),
        producer_tree_sha=git_value(repo, "rev-parse", "HEAD^{tree}"),
        cluster=cluster,
        artifact_root=root,
        sources=tuple(sources),
    )


def control_build_route(declaration: dict, reference: ArtifactRef) -> DockerBuildExecution:
    """Require the exact source input and an explicit route in every sealed control arm."""
    document = read_ref(reference)
    comparison = DefinitionComparison.model_validate(document["comparison"])
    if (
        comparison.source_id != declaration["id"]
        or ActorCensusInput.model_validate(document["current_input"])
        != ActorCensusInput.model_validate(declaration["actor_census_input"])
        or comparison.state not in {ComparisonState.MATCHED, ComparisonState.CURRENT_QUALIFIED}
    ):
        raise ValueError("Control build route belongs to another input or an inconclusive qualification")
    probe = DefinitionProbe.model_validate(read_ref(ArtifactRef.model_validate(document["current"])))
    sample = DeterministicSample.model_validate(read_ref(comparison.sample))
    old_ref = ArtifactRef.model_validate(document["old"])
    old = DefinitionProbe.model_validate(read_ref(old_ref))
    expected = (
        qualify_current_definition(sample, comparison.sample, old, old_ref, probe)
        if comparison.baseline_unreplayable is not None
        else compare_definitions(sample, comparison.sample, old, probe)
    )
    if expected != comparison:
        raise ValueError("Control build route differs from its recomputed qualification")
    if (
        probe.source_id != declaration["id"]
        or probe.definition != comparison.current_definition
        or probe.sample != comparison.sample
        or not probe.tasks
        or any(task.state is not ProbeState.PASSED for task in probe.tasks)
    ):
        raise ValueError("Control build route does not cover its conclusive source panel")
    for task in probe.tasks:
        if not observed_physical_pair(task):
            raise ValueError("Build route requires an actual physical oracle/noop receipt")
        for arm in (("oracle", "result"), ("negative_control", "trial", "result")):
            value = task.observations
            for key in (*arm, "config", "environment", "kwargs", "provisioning"):
                if not isinstance(value, dict) or key not in value:
                    raise ValueError(f"Build route unrecorded in control arms for {task.task_id}")
                value = value[key]
            if value != "declarative":
                raise ValueError(f"Build route unrecorded in control arms for {task.task_id}")
    return DockerBuildExecution.DECLARATIVE


def verify_submission_routes(inputs: RouteCorrectionInputs, repo: Path) -> None:
    """Verify producer archives against their git trees before queuing the frozen worker."""
    for source in inputs.sources:
        if source.static_route is not None:
            document = read_ref(source.static_route)
            if document.get("kind") == "atlas-static-route-derived-from-ingest-v1":
                proof = DerivedStaticRoute.model_validate(document)
                verify_driver_archive(
                    repo,
                    proof.producer_revision,
                    proof.producer_tree_sha,
                    proof.producer_code.uri,
                    proof.producer_code.sha256,
                )
            static_build_route(source.declaration, source.static_route)
        elif source.controls_route is not None:
            control_build_route(source.declaration, source.controls_route)


def static_population_audit(
    source: SourceRouteCorrection,
    population: SourceTextPopulation,
    binding: ActorCensusInput,
    mode: DockerBuildExecution,
    route_reference: ArtifactRef,
    digests: dict[str, str],
    old_audit: dict,
) -> dict:
    """Count every frozen task under its source-bound recorded route."""
    old = source.census_result
    reasons, partitions = Counter(), Counter()
    identifiers = set()
    oracle_count = blocked_count = 0
    for document in population_documents(population):
        task = TaskSpec.model_validate(document)
        if task.id in identifiers:
            raise ValueError("Route correction repeats a frozen task ID")
        identifiers.add(task.id)
        oracle = has_oracle_solution(task)
        oracle_count += int(oracle)
        if not oracle:
            blockers = static_task_blockers(task, mode)
            if blockers - STATIC_REASONS.keys():
                raise ValueError(f"Unclassified static blockers: {sorted(blockers)}")
            blocked_count += bool(blockers)
            reasons.update(blockers)
            partitions[tuple(sorted(blockers))] += 1
    if len(identifiers) != binding.measured_tasks or oracle_count != old["oracle_tasks"]:
        raise ValueError("Route correction changed population or oracle presence")
    return {
        "source_id": source.source_id,
        "input": binding.model_dump(mode="json"),
        "tasks": len(identifiers),
        "oracle_tasks": oracle_count,
        "unique_static_blocked_tasks": None if oracle_count else blocked_count,
        "overlapping_reason_counts": dict(reasons),
        "unique_reason_partitions": [
            {"reasons": list(key), "tasks": count} for key, count in sorted(partitions.items())
        ],
        "docker_build_execution": mode.value,
        "route": route_reference.model_dump(mode="json"),
        "superseded_static_audit": old["static_audit"],
        "task_part_sha256": digests,
        "scanned_task_specs_sha256": old_audit["scanned_task_specs_sha256"],
        "scan_digest_carried_by_exact_part_equality": True,
        "source_commands": 0,
        "provider_creations": 0,
        "model_requests": 0,
        "executability": "unmeasured",
    }


def source_backend_correction(
    source: SourceRouteCorrection,
    population: SourceTextPopulation,
    survey: BackendSurvey,
    digests: dict[str, str],
    mode: DockerBuildExecution,
) -> BackendSourceMap:
    """Validate the frozen source against backend factories with its recorded route."""
    checkers = production_checkers()
    matrix = survey.matrix
    backend = source_map(
        source.source_id,
        population_documents(population),
        matrix,
        checkers,
        digests,
        {role: RuntimeProfile.model_validate(value) for role, value in survey.runtime_defaults.items()},
        source.backend.grading_environment,
        source.backend.integrity_contracts,
        docker_build=mode,
    )
    if backend.task_count != source.declaration["actor_census_input"]["measured_tasks"]:
        raise ValueError("Corrected backend survey changed the frozen population")
    return backend


def corrected_source(
    source: SourceRouteCorrection,
    survey: BackendSurvey,
    root: str,
) -> dict:
    """Scan exact archived task bytes; preserve the old receipts as explicit lineage."""
    declaration = source.declaration
    if declaration["id"] != source.source_id or source.backend.source_id != source.source_id:
        raise ValueError("Route correction has a foreign source")
    if source.static_route is not None and source.controls_route is not None:
        raise ValueError("A source requires one unambiguous sealed route")
    if source.static_route is None and source.controls_route is None:
        return {
            "source_id": source.source_id,
            "state": "UNAVAILABLE",
            "reason": PendingReason.BUILD_ROUTE_UNRECORDED.value,
        }
    if source.static_route is not None:
        route_reference = source.static_route
        mode = static_build_route(declaration, route_reference)
    else:
        assert source.controls_route is not None
        route_reference = source.controls_route
        mode = control_build_route(declaration, route_reference)
    old = source.census_result
    if old["source_id"] != source.source_id or old["declaration"] != declaration:
        raise ValueError("Route correction differs from the frozen census declaration")
    population = SourceTextPopulation.model_validate(old["population"])
    parts = sorted((StoragePath(population.specs_output_dir) / "*.parquet").glob(), key=str)
    digests = {f"{index}:{part.name}": file_sha256(part) for index, part in enumerate(parts)}
    if not parts or sorted(digests.values()) != sorted(source.backend.inputs.values()):
        raise ValueError("Route correction task bytes differ from the frozen backend population")
    binding = ActorCensusInput.model_validate(declaration["actor_census_input"])
    old_audit = read_ref(ArtifactRef.model_validate(old["static_audit"]))
    if old_audit["source_id"] != source.source_id or ActorCensusInput.model_validate(old_audit["input"]) != binding:
        raise ValueError("Route correction differs from the frozen actor input")
    source_root = str(StoragePath(root) / "sources" / canonical_sha256(source.source_id))
    audit = static_population_audit(source, population, binding, mode, route_reference, digests, old_audit)
    audit_ref = seal_json(str(StoragePath(source_root) / "static-audit.json"), audit)
    backend = source_backend_correction(source, population, survey, digests, mode)
    result = {
        **{key: value for key, value in old.items() if key != "result_ref"},
        "prior_result_ref": old.get("result_ref"),
        "static_audit": audit_ref.model_dump(mode="json"),
        "static_blocked_tasks": audit["unique_static_blocked_tasks"],
        "static_reason_counts": audit["overlapping_reason_counts"],
    }
    result_reference = seal_json(str(StoragePath(source_root) / "census-result.json"), result)
    result["result_ref"] = result_reference.model_dump(mode="json")
    return {
        "source_id": source.source_id,
        "state": "MEASURED",
        "route": audit["route"],
        "docker_build_execution": mode.value,
        "tasks": audit["tasks"],
        "census_result": result,
        "backend": backend.model_dump(mode="json"),
        "superseded_backend": source.backend.model_dump(mode="json"),
    }


def run_correction(inputs: RouteCorrectionInputs, reference: ArtifactRef) -> ArtifactRef:
    """Seal one registered regional correction, including every unavailable route."""
    regional_worker(inputs.cluster, inputs.artifact_root, inputs.artifact_root)
    if len({source.source_id for source in inputs.sources}) != len(inputs.sources):
        raise ValueError("Route correction repeats a source")
    census = read_ref(inputs.census)
    survey = BackendSurvey.model_validate(read_ref(inputs.backend))
    rows = {row["source_id"]: row for row in census["results"]}
    backend = {row.source_id: row for row in survey.sources}
    regional_prefix = StoragePath(region_deployment(inputs.cluster).region_prefix)
    for source in inputs.sources:
        if rows.get(source.source_id) != source.census_result or backend.get(source.source_id) != source.backend:
            raise ValueError("Route correction inputs differ from their sealed source evidence")
        population = source.census_result["population"]
        for name in ("path", "specs_output_dir", "main_output_dir"):
            StoragePath(population[name]).relative_to(regional_prefix)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda source: corrected_source(source, survey, inputs.artifact_root), inputs.sources))
    document = {
        "kind": "atlas-census-route-correction-v1",
        "inputs": reference.model_dump(mode="json"),
        "plan": inputs.plan.model_dump(mode="json"),
        "producer_revision": inputs.producer_revision,
        "producer_tree_sha": inputs.producer_tree_sha,
        "census": inputs.census.model_dump(mode="json"),
        "backend": inputs.backend.model_dump(mode="json"),
        "results": results,
        "unavailable": {row["source_id"]: row["reason"] for row in results if row["state"] == "UNAVAILABLE"},
        "source_commands": 0,
        "provider_creations": 0,
        "model_requests": 0,
    }
    receipt = seal_json(str(StoragePath(inputs.artifact_root) / "receipt.json"), document)
    seal_json(str(StoragePath(inputs.artifact_root) / "receipt.ref.json"), receipt.model_dump(mode="json"))
    return receipt
