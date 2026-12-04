# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the derived release plan (R41 brief).

The fixtures build a real frozen layer — real population artifacts, real
census-binding chains, real digest-verified prior pins — and run the real
derivation, so the tests exercise the same code path the release runs. The
applet SQL, the prior catalog, the contract receipts and the freeze revision are
the injected boundaries (the release resolves the real ones at run time).
"""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import (
    ActorCensusInput,
    QualifiedSourceDeclaration,
    SourceDeclaration,
    SourceOrigin,
    source_identifier,
)
from finestore.rl.status_taxonomy import ExclusionClaim, PendingClaim, PendingStage, SourceStatus
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import Backend
from shellbox.requirements import Requirement
from taskcompendium.backend_requirements import backend_schema_sha256

from experiments.post_training.task_curation import atlas_deployment
from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.grader_drift import (
    GraderDriftReference,
    MainRecipeReference,
    SealedRecipeReference,
)
from experiments.post_training.task_curation.lexical_artifacts import ActorCensus, SourceTextPopulation
from experiments.post_training.task_curation.release_stages import (
    declarations as declarations_module,
)
from experiments.post_training.task_curation.release_stages import declarations as declarations_stage
from experiments.post_training.task_curation.release_stages import graph as graph_module
from experiments.post_training.task_curation.release_stages import plan_derivation
from experiments.post_training.task_curation.release_stages import (
    preflight_slices as preflight_slices_module,
)
from experiments.post_training.task_curation.release_stages import (
    qc_browse as qc_browse_stage,
)
from experiments.post_training.task_curation.release_stages import (
    snapshot_publication as snapshot_publication_stage,
)
from experiments.post_training.task_curation.release_stages.graph import (
    ReleasePlan,
    graph_nodes,
    release_graph,
)
from experiments.post_training.task_curation.release_stages.lifecycle_inventory import lifecycle_inventory
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json
from experiments.post_training.task_curation.release_stages.plan_derivation import (
    derive_release_plan,
    read_prior_catalog_state,
    seal_derivation,
)
from experiments.post_training.task_curation.release_stages.preflight_slices import (
    SliceSelection,
    _snapshot_publication_witness,
    slice_inputs,
    slice_runner,
)
from experiments.post_training.task_curation.release_stages.refresh_inclusions import (
    InclusionObligation,
    SourceRefreshRule,
)
from experiments.post_training.task_curation.release_stages.release_config import (
    ExcludedSource,
    PriorRelease,
    ReleaseConfig,
    RemovedSource,
)
from experiments.post_training.task_curation.tests.release_graph_fixtures import fixture_plan
from lib.taskcompendium.tests.deduplication_fixtures import deduplication_evidence

CLUSTER = "derivation-test-region"
RETAINED_ID = "Marin:fixture"
TARGET_ID = "Marin:fixture-target"
LATE_ID = "Marin:late-admission"
REMOVED_ID = "Marin:removed-fixture"
PRIOR_LOAD_ID = "b" * 32
PRIOR_CURRICULUM_LOAD_ID = "2" * 32
FREEZE_REVISION = "a" * 40
FREEZE_ARTIFACT_VERSION = "2026.11.25.1010"
HEAD = "d" * 40
REPO_ROOT = Path(plan_derivation.__file__).parents[4]


def _task_spec(name: str, index: int) -> dict:
    """A minimal task-spec document; the derivation only counts population rows."""
    return {"task_id": f"{name}-{index}"}


def _write_population(tmp_path: Path, source_id: str, name: str, task_count: int) -> str:
    """A frozen population artifact over ``task_count`` tasks; returns its directory.

    The artifacts live under the deployment's region prefix, as real populations do.
    """
    population_dir = tmp_path / "region" / "populations" / name
    specs_dir = tmp_path / "region" / "specs" / name
    specs_dir.mkdir(parents=True, exist_ok=True)
    population_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"task_spec": json.dumps(_task_spec(name, i)), "runtime": "{}"} for i in range(task_count)]
    pq.write_table(pa.Table.from_pylist(rows), specs_dir / "part-00000.parquet", compression="zstd")
    population = SourceTextPopulation(
        path=str(population_dir),
        source_id=source_id,
        dataset_id=name,
        dataset_revision="1",
        source_version="1",
        converter_revision="1",
        text_renderer_version="1",
        task_count=task_count,
        text_sha256="e" * 64,
        task_specs_sha256="f" * 64,
        main_output_dir=str(tmp_path / "main" / name),
        specs_output_dir=str(specs_dir),
        converter_rejections={},
        admission_rejections={},
    )
    write_record(
        ArtifactRecord(
            output_path=str(population_dir),
            result_type=result_type_name(SourceTextPopulation),
            result=population.result_payload(),
        )
    )
    return str(population_dir)


def _declaration(source_id: str, population_dir: str) -> QualifiedSourceDeclaration:
    short = source_id.removeprefix("Marin:")
    return QualifiedSourceDeclaration(
        id=source_identifier(SourceOrigin.MARIN, short, None, None),
        display_name=f"Marin · {short}",
        origin="Marin",
        build_path=short,
        upstream_dataset=short,
        upstream_name=short,
        current_release={"repo": short, "revision": "1", "url": "https://example.org/pin"},
        family=short,
        tags=[],
        task_count=2,
        within_source_dedup=deduplication_evidence(short, "1", "1", count=2),
        notes="",
        dataset_id=short,
        dataset_revision="1",
        url=None,
        type="RLVR",
        turns="Single-turn",
        is_benchmark=False,
        kind="Dataset",
        status="Available",
        pipeline={"name": short, "version": "1", "source": short, "revision": "1", "files": []},
        daytona_safety="not_applicable",
        daytona_snapshot_count=0,
        daytona_machine_slots=0,
        daytona_execution_failures=0,
        daytona_count_basis="Fixture contains no actor environment.",
        intended_use="train",
        actor_census_input=ActorCensusInput(
            dataset_id=short,
            dataset_revision="1",
            converter_version="1",
            converter_revision="1",
            measured_tasks=2,
            task_specs_sha256="f" * 64,
            evidence_url=str(Path(population_dir) / ".artifact.json"),
        ),
    )


def _source_layer(tmp_path: Path, source_ids: tuple[str, ...]) -> dict:
    """The fixture sources layer: canonical-id keyed sources with real populations."""
    sources = {}
    for source_id in source_ids:
        population_dir = _write_population(tmp_path, source_id, source_id.removeprefix("Marin:"), task_count=2)
        sources[source_id] = SimpleNamespace(
            info=SimpleNamespace(id=source_id, oracle_filtration=None),
            declaration=_declaration(source_id, population_dir),
        )
    return sources


def _declaration_dump(layer: dict) -> dict:
    return {source_id: source.declaration.model_dump(mode="json") for source_id, source in layer.items()}


@pytest.mark.parametrize("evidence", ["current", "foreign_population", "changed_preview", "incomplete"])
def test_derivation_resolves_the_complete_integrity_group_artifact(tmp_path, evidence):
    population_dir = _write_population(tmp_path, TARGET_ID, "fixture-target", task_count=65)
    groups = [{"id": "shared-source", "count": 1, "harness_policy": {"test": index}} for index in range(65)]
    full_path = tmp_path / "integrity-contracts.json"
    summary = {"groups": groups[:64], "distinct_groups": 65, "evidence_url": str(full_path)}
    actor_path = tmp_path / "actor"
    actor = ActorCensus(
        path=str(actor_path),
        source_id=TARGET_ID,
        dataset_id="fixture-target",
        dataset_revision="1",
        converter_version="1",
        converter_revision="1",
        input_artifact=population_dir,
        task_specs_sha256="f" * 64,
        task_count=65,
        daytona_safety="not_applicable",
        daytona_snapshot_count=0,
        daytona_machine_slots=0,
        daytona_execution_failures=0,
        daytona_count_basis="Fixture contains no actor environment.",
        daytona_unsafe_reasons=[],
        daytona_unsafe_details={},
        daytona_unsafe_counts={},
        daytona_roles={},
        actor_environment_counts={},
        empty_declared_environment_tasks={},
        snapshot_sizes={},
        execution_failures={},
        mapping_failures={},
        integrity_contracts=summary,
    )
    write_record(
        ArtifactRecord(
            output_path=str(actor_path), result_type=result_type_name(ActorCensus), result=actor.result_payload()
        )
    )
    full = {"groups": groups, "input_artifact": population_dir}
    if evidence == "foreign_population":
        full["input_artifact"] = str(tmp_path / "foreign-population")
    if evidence == "changed_preview":
        full["groups"] = [{**groups[0], "count": 2}, *groups[1:]]
    if evidence == "incomplete":
        full["groups"] = groups[:-1]
    full_path.write_text(json.dumps(full))
    declaration = _declaration(TARGET_ID, population_dir)
    binding = declaration.actor_census_input
    assert binding is not None
    source = SimpleNamespace(
        info=SimpleNamespace(id=TARGET_ID, oracle_filtration=None),
        declaration=declaration.model_copy(
            update={
                "task_count": 65,
                "within_source_dedup": deduplication_evidence("fixture-target", "1", "1", count=65),
                "actor_census_input": binding.model_copy(
                    update={"measured_tasks": 65, "evidence_url": str(actor_path / ".artifact.json")}
                ),
            }
        ),
    )
    if evidence != "current":
        with pytest.raises(ValueError, match="integrity"):
            plan_derivation._target_integrity_contract(TARGET_ID, source)
        return
    resolved = plan_derivation._target_integrity_contract(TARGET_ID, source)
    assert resolved == {**summary, "groups": groups}


def _prior_pins(tmp_path: Path, declared: dict) -> PriorRelease:
    """Digest-bound prior-state pins over local fixture documents."""

    def pin(name: str, document) -> dict:
        path = tmp_path / "prior" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, sort_keys=True))
        return {"uri": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    return PriorRelease(
        release_id="priorrelease",
        declarations=ArtifactRef(**pin("declarations", declared)),
        identity=ArtifactRef(**pin("identity", {"fingerprints": {}, "reviews": []})),
        backend=ArtifactRef(**pin("backend", {"sources": [], "snapshot_id": "assembly-prior-v1"})),
        composed_release=ArtifactRef(
            **pin("composed_release", {"release_id": "priorrelease", "inventory": list(declared.values())})
        ),
        composed_coverage=ArtifactRef(**pin("composed_coverage", {"coverage": {}})),
        oracle_inventory=ArtifactRef(**pin("oracle_inventory", {"sources": 2})),
        source_counts=ArtifactRef(**pin("source_counts", {"sources": 2})),
    )


def _served_curriculum_row(tmp_path: Path, declarations: dict[str, dict]) -> dict:
    """A newer served curriculum with real digest-bound sidecar documents."""

    def pin(name: str, document: dict) -> dict:
        path = tmp_path / "served-curriculum" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, sort_keys=True))
        return {"uri": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    tasks = sum(row["task_count"] for row in declarations.values())
    release = pin(
        "release",
        {
            "release_id": "served-curriculum",
            "curriculum_key": "fixture",
            "task_count": tasks,
            "inventory": list(declarations.values()),
        },
    )
    coverage = pin(
        "coverage",
        {
            "coverage_id": "served-coverage",
            "alignment_release_id": "served-curriculum",
            "curriculum_key": "fixture",
            "task_count": tasks,
        },
    )
    confidence = pin("confidence", {"release": release, "coverage": coverage})
    return {
        "load_id": PRIOR_CURRICULUM_LOAD_ID,
        "release_id": "served-coverage",
        "release_uri": release["uri"],
        "confidence": confidence,
    }


def _applet_query(prior_load_id: str, curriculum_load_id: str, panels: list[str], available: list[str]):
    """The applet SQL the prior-state reads run, faked at the row level."""

    def query(sql: str, parameters: dict) -> dict:
        if "FROM atlas_current" in sql:
            return {"rows": [{"load_id": prior_load_id}]}
        if "FROM curriculum_current" in sql:
            return {"rows": [{"load_id": curriculum_load_id}]}
        if "FROM atlas_review_current" in sql:
            after = parameters.get("after")
            rows = [{"source_id": source_id} for source_id in sorted(panels) if after is None or source_id > after][:500]
            return {"rows": rows}
        if "FROM atlas_sources" in sql:
            return {"rows": [{"source_id": source_id} for source_id in sorted(available)]}
        raise AssertionError(f"unexpected derivation query: {sql}")

    return query


def _catalog_factory(source_ids: tuple[str, ...], declarations: dict[str, dict] | None = None):
    declarations = declarations or {}
    catalog = SimpleNamespace(
        current=lambda: SimpleNamespace(snapshot_id="assembly-prior-v1"),
        sources=lambda snapshot_id, pending_stage_of=None: [
            SimpleNamespace(id=source_id, declaration=declarations.get(source_id, {})) for source_id in source_ids
        ],
    )
    return lambda root: catalog


@pytest.fixture
def frozen_layer(tmp_path, monkeypatch):
    """The fixture frozen layer: real populations, injected boundaries."""
    # The fixture layer runs real repo sources; the lifecycle admission check is stubbed
    # so fixture boundaries stay injected rather than gating on catalog evidence.
    monkeypatch.setattr(declarations_stage, "require_lifecycle_declaration", lambda declaration: None)
    monkeypatch.setattr(plan_derivation, "_verify_freeze", lambda repo_root, revision: HEAD)
    monkeypatch.setattr(plan_derivation, "_freeze_artifact_version", lambda repo_root, revision: FREEZE_ARTIFACT_VERSION)
    registry_index = tmp_path / "registry-index.json"
    registry_index.write_text(
        json.dumps(
            {
                "revision": "registryrev",
                "sources": {RETAINED_ID: {"repo": "r"}, TARGET_ID: {"repo": "r"}, LATE_ID: {"repo": "r"}},
            }
        )
    )
    monkeypatch.setattr(plan_derivation, "REGISTRY_INDEX_PATH", registry_index)
    return tmp_path


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    deployment = atlas_deployment.RegionDeployment(
        cluster=CLUSTER,
        region_label="alpha",
        region_prefix=f"{tmp_path}/region/",
        catalog_root=f"{tmp_path}/catalog/production",
    )
    monkeypatch.setitem(atlas_deployment.REGION_DEPLOYMENTS, CLUSTER, deployment)
    return deployment


def _config(prior: PriorRelease, **overrides) -> ReleaseConfig:
    defaults = dict(
        release_id="testrelease",
        cluster=CLUSTER,
        freeze_source_revision=FREEZE_REVISION,
        prior_release=prior,
        prior_snapshot_id="assembly-prior-v1",
        production_version=41,
        preview_base_version=30,
    )
    defaults.update(overrides)
    return ReleaseConfig(**defaults)


def _derive(
    tmp_path: Path,
    layer: dict,
    config: ReleaseConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    panels: list[str],
    available: list[str],
    catalog_source_ids: tuple[str, ...] = (RETAINED_ID,),
    contract_tasks: dict[str, int] | None = None,
    refresh_rules: tuple[SourceRefreshRule, ...] = (),
    lifecycle: tuple = (),
) -> plan_derivation.DerivedRelease:
    """Run the real derivation over the fixture layer with injected boundaries."""
    receipts = contract_tasks if contract_tasks is not None else {TARGET_ID: 2}
    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory(receipts))
    return derive_release_plan(
        config,
        refresh_rules=refresh_rules,
        lifecycle=lifecycle,
        repo_root=REPO_ROOT,
        query=_applet_query(PRIOR_LOAD_ID, PRIOR_CURRICULUM_LOAD_ID, panels, available),
        sources_fn=lambda: layer,
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory(catalog_source_ids),
            receipt_keys_fn=lambda: {},
        ),
    )


def _contract_receipts_factory(measured_tasks: dict[str, int]):
    receipts = {
        source_id: SimpleNamespace(input=SimpleNamespace(measured_tasks=tasks))
        for source_id, tasks in measured_tasks.items()
    }
    return lambda: receipts


@pytest.fixture(autouse=True)
def _no_deliberate_exclusions(monkeypatch):
    """The policy's real deliberate exclusions name production sources the fixtures
    never declare; tests opt in explicitly."""
    monkeypatch.setattr(plan_derivation, "DELIBERATE_EXCLUSIONS", {})


def test_recut_retains_against_the_served_state(tmp_path, frozen_layer, deployment, monkeypatch):
    """A re-cut (the catalog serves a snapshot this release published, not the config's
    pinned prior snapshot) retains against what is SERVED: the compose and the
    declaration drift gate read the served declarations and surveys, sealed under the
    release prefix as the retained prior state."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")

    served_declarations = _declaration_dump(layer)
    survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "git_revision": "c" * 40,
        "schema_sha256": "0" * 64,
        "runtime_defaults": {
            "agent": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
            "grader": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
        },
        "matrix": [
            {"backend": backend, "requirement": requirement, "support": "supported", "evidence": [], "note": ""}
            for backend in sorted({b.value for b in Backend} | {"iris"})
            for requirement in [r.value for r in Requirement]
        ],
        "deployment_limits": {},
        "deployment_classes": {},
        "sources": [],
    }
    identity_survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "fingerprints": {},
        "reviews": [],
        "groups": [],
        "judge": None,
    }

    def query(sql: str, parameters: dict) -> dict:
        if "FROM atlas_current" in sql:
            return {"rows": [{"load_id": PRIOR_LOAD_ID}]}
        if "FROM curriculum_current" in sql:
            return {"rows": [{"load_id": PRIOR_CURRICULUM_LOAD_ID}]}
        if "FROM curriculum_loads" in sql:
            assert parameters == {"load": PRIOR_CURRICULUM_LOAD_ID}
            return {"rows": [_served_curriculum_row(tmp_path, served_declarations)]}
        if "FROM atlas_review_current" in sql:
            return {"rows": []}
        if "FROM atlas_sources" in sql:
            if "declaration->>'status'" in sql:
                return {"rows": [{"source_id": RETAINED_ID}]}
            if "source_fingerprint IS NOT NULL" in sql:
                return {"rows": []}
            if "duplicate_group IS NOT NULL" in sql:
                return {"rows": []}
            return {"rows": [{"source_id": source_id} for source_id in sorted(served_declarations)]}
        if "FROM atlas_backend_surveys" in sql:
            return {"rows": [{"survey": survey, "survey_id": "served-survey"}]}
        if "FROM atlas_identity_surveys" in sql:
            return {"rows": [{"metadata": identity_survey, "survey_id": "served-identity"}]}
        if "FROM atlas_backend_sources" in sql:
            return {"rows": []}
        if "FROM atlas_backend_cells" in sql:
            return {"rows": [{"cell": cell} for cell in survey["matrix"]]}
        if "FROM atlas_duplicate_reviews" in sql:
            return {"rows": []}
        raise AssertionError(f"unexpected derivation query: {sql}")

    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=query,
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    pins = plan.pins
    assert pins.prior_declarations.uri.endswith("prior-state/declarations.json")
    assert pins.prior_identity.uri.endswith("prior-state/identity.json")
    assert pins.prior_backend.uri.endswith("prior-state/backend.json")
    # The config's older curriculum must not silently replace the served one.
    assert pins.prior_release != prior.composed_release
    assert pins.prior_coverage != prior.composed_coverage
    served_release = plan_derivation._verify_prior_pin(pins.prior_release, "served release")
    served_coverage = plan_derivation._verify_prior_pin(pins.prior_coverage, "served coverage")
    assert served_release["release_id"] == "served-curriculum"
    assert served_coverage["alignment_release_id"] == served_release["release_id"]
    assert served_coverage["task_count"] == sum(row["task_count"] for row in served_declarations.values())
    deployment = region_deployment(CLUSTER)
    release_root = f"{deployment.region_prefix}preview-release/testrelease-{FREEZE_ARTIFACT_VERSION}"
    sealed = json.loads(StoragePath(f"{release_root}/prior-state/declarations.json").read_bytes())
    # the flat source map: every prior-declarations consumer reads this shape
    assert sorted(sealed) == sorted(source_id for source_id in served_declarations if source_id in (RETAINED_ID,))
    assert sealed[RETAINED_ID] == served_declarations[RETAINED_ID]
    backend = json.loads(StoragePath(f"{release_root}/prior-state/backend.json").read_bytes())
    assert backend["snapshot_id"] == "assembly-served-prior-v1"
    identity = json.loads(StoragePath(f"{release_root}/prior-state/identity.json").read_bytes())
    assert identity["snapshot_id"] == "assembly-served-prior-v1"


def test_derive_release_plan_from_fixture_state(tmp_path, frozen_layer, deployment, monkeypatch):
    """Every expected_* is measured from the fixture state; nothing is hand-typed."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior)
    derived = _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])

    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    measured = derived.receipt["measured"]
    assert measured["declared_source_count"] == 2
    assert measured["prior_source_count"] == 1
    assert plan.targets == (TARGET_ID,)
    assert plan.expected_source_count == 2
    assert plan.expected_prior_sources == 1
    assert plan.expected_population_tasks == 4
    assert plan.populations == {
        RETAINED_ID: str(tmp_path / "region" / "populations" / "fixture"),
        TARGET_ID: str(tmp_path / "region" / "populations" / "fixture-target"),
    }
    assert plan.expected_panels == 1 and plan.expected_browse_source_count == 1
    assert plan.expected_selected_panels == 1
    assert plan.expected_contract_count == 1 and plan.expected_contract_tasks == 2
    assert plan.prior.load_id == PRIOR_LOAD_ID
    assert plan.prior_curriculum_load_id == PRIOR_CURRICULUM_LOAD_ID
    assert plan.prior_snapshot_id == "assembly-prior-v1"
    assert plan.previously_available == (RETAINED_ID,)
    assert plan.qc_exclusions == ()
    assert plan.artifact_version == FREEZE_ARTIFACT_VERSION
    assert plan.release_root == f"{deployment.region_prefix}preview-release/testrelease-{FREEZE_ARTIFACT_VERSION}"
    assert plan.catalog_target_load_id != plan.curriculum_target_load_id
    assert len(plan.catalog_target_load_id) == 32
    assert plan.catalog_target_load_id == _rederived_catalog_load_id(plan)
    # The measured dependency is computed from the real requirement module.
    module = REPO_ROOT / plan.measured.module
    assert module.name == "models.py"
    assert plan.measured.schema_sha256 == backend_schema_sha256()
    assert plan.measured.sha256 == hashlib.sha256(module.read_bytes()).hexdigest()
    assert plan.measured.revision == FREEZE_REVISION
    assert plan.validation_integrity_contracts == {}


def test_derivation_carries_the_executed_admission_routes_pin_from_the_config(
    tmp_path, frozen_layer, deployment, monkeypatch
):
    """The config's routes manifest pin threads into the derived plan's pins.

    Without this the census-inputs wiring is dormant: a real derivation would
    seal the plan with the pin unset and fall back to the stale static-binding
    path for docker-carrying pre-strictness admissions.
    """
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    manifest = seal_json(
        str(tmp_path / "routes-manifest.json"),
        {"kind": "atlas-executed-admission-routes-v1", "sources": {}},
    )
    routed = _config(prior, executed_admission_routes=ArtifactRef(uri=manifest.uri, sha256=manifest.sha256))
    derived = _derive(tmp_path, layer, routed, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.pins.executed_admission_routes == ArtifactRef(uri=manifest.uri, sha256=manifest.sha256)

    # A config without the pin derives a plan without it: old configs keep
    # their fingerprint and pre-routes plans reseal byte-identically.
    plain = _config(prior)
    derived = _derive(tmp_path, layer, plain, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.pins.executed_admission_routes is None
    assert "executed_admission_routes" not in plan.pins.model_dump(mode="json")


def test_release_derivation_freezes_explicit_inclusion_rulings_and_refuses_omissions(
    tmp_path, frozen_layer, deployment, monkeypatch
):
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    rule = SourceRefreshRule(
        source_id=LATE_ID, inclusion_obligation=InclusionObligation(ruling="Explicit next-refresh ruling")
    )
    with pytest.raises(ValueError, match="inclusion obligations are missing"):
        _derive(
            tmp_path,
            layer,
            _config(prior),
            monkeypatch,
            panels=[RETAINED_ID],
            available=[RETAINED_ID],
            refresh_rules=(rule,),
        )
    included = rule.model_copy(update={"source_id": TARGET_ID})
    derived = _derive(
        tmp_path,
        layer,
        _config(prior),
        monkeypatch,
        panels=[RETAINED_ID],
        available=[RETAINED_ID],
        refresh_rules=(included,),
    )
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.refresh_rules == (included,)
    assert derived.receipt["refresh_inclusions"][0]["source_id"] == TARGET_ID


def test_contract_total_uses_the_frozen_population_instead_of_an_old_receipt(
    tmp_path, frozen_layer, deployment, monkeypatch
):
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    derived = _derive(
        tmp_path,
        layer,
        _config(prior),
        monkeypatch,
        panels=[RETAINED_ID],
        available=[RETAINED_ID],
        contract_tasks={TARGET_ID: 1},
    )
    assert derived.plan_document["expected_contract_tasks"] == 2
    assert derived.plan_document["expected_population_tasks"] == 4


def _rederived_catalog_load_id(plan: ReleasePlan) -> str:
    identity = {
        "release_id": plan.release_id,
        "snapshot_id": plan.snapshot_id,
        "prior_load_id": plan.prior.load_id,
        "artifact_version": plan.artifact_version,
        "source_revision": plan.source_revision,
    }
    document = {"kind": "atlas-catalog-target-load", **identity}
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()[:32]


def test_derivation_refuses_unresolvable_populations(tmp_path, frozen_layer, deployment, monkeypatch):
    """A declared source without census evidence fails the derivation, itemized."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    broken_input = ActorCensusInput(
        dataset_id="x",
        dataset_revision="1",
        converter_version="1",
        converter_revision="1",
        measured_tasks=2,
        task_specs_sha256="f" * 64,
        evidence_url=str(tmp_path / "absent" / ".artifact.json"),
    )
    layer[RETAINED_ID].declaration = layer[RETAINED_ID].declaration.model_copy(
        update={"actor_census_input": broken_input}
    )
    config = _config(_prior_pins(tmp_path, _declaration_dump(layer)))
    with pytest.raises(ValueError, match="no resolvable frozen population"):
        _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])


@pytest.mark.parametrize("lagging_projection", ["declarations", "composed_release"])
def test_derivation_targets_changed_existing_populations(
    tmp_path, frozen_layer, deployment, monkeypatch, lagging_projection
):
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    declared = _declaration_dump(layer)
    prior = _prior_pins(tmp_path, declared)
    old = {**declared[RETAINED_ID], "dataset_revision": "old-pin"}
    ref = getattr(prior, lagging_projection)
    path = Path(ref.uri)
    document = {**declared, RETAINED_ID: old} if lagging_projection == "declarations" else {"inventory": [old]}
    path.write_text(json.dumps(document))
    prior = prior.model_copy(
        update={lagging_projection: ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())}
    )
    derived = _derive(
        tmp_path,
        layer,
        _config(prior),
        monkeypatch,
        panels=[RETAINED_ID],
        available=[RETAINED_ID],
        contract_tasks={RETAINED_ID: 2, TARGET_ID: 2},
    )
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert set(plan.targets) == {RETAINED_ID, TARGET_ID}
    assert plan.expected_contract_tasks == 4
    assert derived.receipt["measured"]["replacement_sources"] == [RETAINED_ID]
    if lagging_projection == "declarations":
        assert plan.qc_exclusions == ()
        assert derived.receipt["measured"]["qc_copy_exclusions"] == [RETAINED_ID]
        assert plan.expected_browse_source_count == plan.expected_panels == 0
        assert plan.expected_selected_panels == 0
    else:
        assert plan.qc_exclusions == ()
        assert derived.receipt["measured"]["qc_copy_exclusions"] == []
        assert plan.expected_browse_source_count == plan.expected_selected_panels == 1


@pytest.mark.parametrize("status", [SourceStatus.PENDING, SourceStatus.EXCLUDED, SourceStatus.DEPRECATED])
def test_status_demotion_withdraws_unchanged_prior_payload_and_keeps_unpinned_catalog_row(
    tmp_path, frozen_layer, deployment, monkeypatch, status
):
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    claim = ExclusionClaim.model_validate(
        {
            "reason": "execution-requirement-missing",
            "evidence": {
                "kind": "receipt",
                "message": "Measured missing runtime contract",
                "uri": "https://example.test/control",
                "sha256": "a" * 64,
            },
        }
    )
    old_input = layer[RETAINED_ID].declaration.actor_census_input
    layer[RETAINED_ID].declaration = layer[RETAINED_ID].declaration.model_copy(
        update={
            "status": status,
            "exclusion_claims": [claim] if status is SourceStatus.EXCLUDED else [],
            "stage": PendingStage.MEASUREMENTS_PENDING if status is SourceStatus.PENDING else None,
            "pending_claims": (
                [PendingClaim(reason="filtration-incomplete", evidence=claim.evidence)]
                if status is SourceStatus.PENDING
                else []
            ),
            "replacement_source_id": TARGET_ID if status is SourceStatus.DEPRECATED else None,
        }
    )
    unpinned_id = "Marin:unpinned-fixture"
    unpinned = _declaration(unpinned_id, "unmeasured").model_dump(mode="json")
    unpinned = {key: value for key, value in unpinned.items() if key in SourceDeclaration.model_fields}
    unpinned.update(
        status="Excluded",
        exclusion_claims=[claim.model_dump(mode="json")],
        dataset_id=None,
        dataset_revision=None,
        pipeline=None,
        task_count=None,
    )
    layer[unpinned_id] = SimpleNamespace(
        info=SimpleNamespace(id=unpinned_id, oracle_filtration=None),
        declaration=SourceDeclaration.model_validate(unpinned),
    )
    lifecycle = lifecycle_inventory(_declaration_dump(layer), (), ())
    monkeypatch.setattr(plan_derivation, "DELIBERATE_EXCLUSIONS", {RETAINED_ID: "Legacy pin hold"})
    rules = (
        SourceRefreshRule(source_id=unpinned_id, inclusion_obligation=InclusionObligation(ruling="Include metadata")),
    )
    derived = _derive(
        tmp_path,
        layer,
        _config(prior),
        monkeypatch,
        panels=[RETAINED_ID],
        available=[RETAINED_ID],
        lifecycle=lifecycle,
        refresh_rules=rules,
    )
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.targets == (TARGET_ID,) and plan.removed_sources == (RETAINED_ID,)
    assert plan.deliberate_exclusions == ()
    assert set(plan.populations) == {TARGET_ID} and plan.expected_population_tasks == 2
    assert plan.expected_panels == 0
    assert {row.id: row.status for row in plan.lifecycle_inventory} == {
        RETAINED_ID: status,
        TARGET_ID: SourceStatus.AVAILABLE,
        unpinned_id: SourceStatus.EXCLUDED,
    }
    assert layer[RETAINED_ID].declaration.actor_census_input == old_input
    assert derived.receipt["payload_withdrawals"][RETAINED_ID]["status"] == status.value
    assert derived.receipt["refresh_inclusions"][0]["source_id"] == unpinned_id


def test_derivation_applies_config_policy(tmp_path, frozen_layer, deployment, monkeypatch):
    """Removals and QC exclusions ride from the config into the derived plan.

    The removed source is already staged out of the frozen layer (the pending
    mechanism): it stays in the prior state, is named in removed_sources, and its
    QC exclusion drops the prior panel.
    """
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(
        prior,
        removed_sources=(RemovedSource(source_id=REMOVED_ID, reason="staged for intake"),),
        qc_exclusions=(ExcludedSource(source_id=REMOVED_ID, reason="its rebuilt panel is stale"),),
    )
    derived = _derive(
        tmp_path,
        layer,
        config,
        monkeypatch,
        panels=[RETAINED_ID, REMOVED_ID],
        available=[RETAINED_ID],
        catalog_source_ids=(RETAINED_ID, REMOVED_ID),
    )
    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    assert plan.removed_sources == (REMOVED_ID,)
    assert REMOVED_ID not in plan.populations
    assert plan.targets == (TARGET_ID,)
    assert plan.qc_exclusions == (REMOVED_ID,)
    assert plan.expected_panels == 1 and plan.expected_browse_source_count == 1


def test_derivation_refuses_a_removal_the_layer_still_declares(tmp_path, frozen_layer, deployment, monkeypatch):
    """A removal the frozen layer still carries refuses with the itemized list."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    config = _config(
        _prior_pins(tmp_path, _declaration_dump(layer)),
        removed_sources=(RemovedSource(source_id=RETAINED_ID, reason="fixture"),),
    )
    with pytest.raises(ValueError, match="planned removals"):
        _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])


def test_mid_cut_admission_does_not_move_the_frozen_plan(tmp_path, frozen_layer, deployment, monkeypatch):
    """The sealed plan survives a post-freeze admission unchanged and refuses a moved one."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    config = _config(_prior_pins(tmp_path, _declaration_dump(layer)))
    derived = _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    release_root = derived.plan_document["release_root"]
    seal_derivation(release_root, derived)
    sealed = (Path(release_root) / "release-plan.json").read_bytes()

    # A resume re-derives at the same freeze: byte-identical, the seal is idempotent.
    derived_again = _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    assert derived_again.plan_document == derived.plan_document
    seal_derivation(release_root, derived_again)
    assert (Path(release_root) / "release-plan.json").read_bytes() == sealed

    # A mid-cut admission lands on the branch after the freeze: the frozen layer the
    # derivation reads never contains it, and a deliberately re-derived plan cannot
    # silently replace the sealed one.
    late_layer = dict(layer)
    late_layer[LATE_ID] = _source_layer(tmp_path, (LATE_ID,))[LATE_ID]
    late_config = _config(_prior_pins(tmp_path, _declaration_dump(late_layer)))
    late_derived = _derive(
        tmp_path,
        late_layer,
        late_config,
        monkeypatch,
        panels=[RETAINED_ID],
        available=[RETAINED_ID],
        catalog_source_ids=(RETAINED_ID,),
        contract_tasks={TARGET_ID: 2, LATE_ID: 2},
    )
    assert LATE_ID in late_derived.plan_document["populations"]
    assert LATE_ID not in derived.plan_document["populations"]
    with pytest.raises(ValueError, match="different content"):
        seal_derivation(release_root, late_derived)
    assert (Path(release_root) / "release-plan.json").read_bytes() == sealed


def test_interrupted_derivation_resumes_at_the_same_version(tmp_path, frozen_layer, deployment, monkeypatch):
    """An interrupted release resumes: same sealed plan, same graph fingerprints."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    config = _config(_prior_pins(tmp_path, _declaration_dump(layer)))
    derived = _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    release_root = derived.plan_document["release_root"]
    seal_derivation(release_root, derived)
    sealed = (Path(release_root) / "release-plan.json").read_bytes()
    sealed_receipt = (Path(release_root) / "derivation-receipt.json").read_bytes()
    plan = ReleasePlan.model_validate(derived.plan_document)
    fingerprints_before = {node["name"]: node["fingerprint"] for node in graph_nodes(release_graph(plan))}

    # The interruption sealed nothing beyond the plan; the resume re-derives, and
    # every graph fingerprint matches so the runner skips sealed nodes instead of
    # rerunning them.
    derived_again = _derive(tmp_path, layer, config, monkeypatch, panels=[RETAINED_ID], available=[RETAINED_ID])
    derived_again = replace(
        derived_again, receipt={**derived_again.receipt, "generated_at": "2099-01-01T00:00:00+00:00"}
    )
    seal_derivation(release_root, derived_again)
    resumed_plan = ReleasePlan.model_validate(derived_again.plan_document)
    fingerprints_after = {node["name"]: node["fingerprint"] for node in graph_nodes(release_graph(resumed_plan))}
    assert fingerprints_before == fingerprints_after
    assert (Path(release_root) / "release-plan.json").read_bytes() == sealed
    assert (Path(release_root) / "derivation-receipt.json").read_bytes() == sealed_receipt
    changed_measurement = replace(
        derived_again,
        receipt={
            **derived_again.receipt,
            "measured": {**derived_again.receipt["measured"], "expected_population_tasks": 999},
        },
    )
    with pytest.raises(ValueError, match="release inputs moved"):
        seal_derivation(release_root, changed_measurement)
    assert (Path(release_root) / "derivation-receipt.json").read_bytes() == sealed_receipt


def test_read_prior_catalog_state_measurements(tmp_path, frozen_layer, deployment):
    """The prior-state reader measures the load, curriculum, panels and availability."""
    query = _applet_query(
        PRIOR_LOAD_ID,
        PRIOR_CURRICULUM_LOAD_ID,
        panels=[RETAINED_ID, TARGET_ID],
        available=[RETAINED_ID],
    )
    state = read_prior_catalog_state(
        deployment.catalog_root,
        query,
        catalog_factory=_catalog_factory((RETAINED_ID, TARGET_ID)),
        receipt_keys_fn=lambda: {},
    )
    assert state.snapshot_id == "assembly-prior-v1"
    assert state.source_ids == (RETAINED_ID, TARGET_ID)
    assert state.load_id == PRIOR_LOAD_ID
    assert state.curriculum_load_id == PRIOR_CURRICULUM_LOAD_ID
    assert state.review_panel_source_ids == (RETAINED_ID, TARGET_ID)
    assert state.available_source_ids == (RETAINED_ID,)
    assert state.snapshot_uri.endswith("w=assembly-prior-v1-catalog")


def test_read_prior_catalog_state_refuses_a_moving_pointer(tmp_path, frozen_layer, deployment):
    """A catalog pointer without a selected load refuses."""
    query = _applet_query("", PRIOR_CURRICULUM_LOAD_ID, panels=[], available=[])
    with pytest.raises(ValueError, match="no selected load"):
        read_prior_catalog_state(
            deployment.catalog_root,
            query,
            catalog_factory=_catalog_factory((RETAINED_ID,)),
            receipt_keys_fn=lambda: {},
        )


def test_snapshot_publication_witness_runs_the_real_check_path(tmp_path, frozen_layer, deployment, monkeypatch):
    """The prior witness runs snapshot publication's real pre-upstream check path.

    It verifies the repo state (the git-less-bundle bug class), extracts the
    current declarations and checks prior drift against the digest-verified pin
    — and it refuses drifted priors, the failure the release would hit later.
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "Fixture",
        ],
        cwd=checkout,
        check=True,
    )
    monkeypatch.setattr(preflight_slices_module, "REPO_ROOT", checkout)
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    monkeypatch.setattr(snapshot_publication_stage, "all_sources", lambda: layer)
    # The fixture layer runs real repo sources; the lifecycle admission check is stubbed
    # so fixture boundaries stay injected rather than gating on catalog evidence.
    monkeypatch.setattr(declarations_stage, "require_lifecycle_declaration", lambda declaration: None)
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    plan = plan.model_copy(
        update={
            # verify_repo_state is the real path: the pinned revision must be a
            # revision the deriving checkout actually contains.
            "source_revision": (
                subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=checkout, capture_output=True, text=True, check=True
                ).stdout.strip()
            ),
            "targets": (TARGET_ID,),
            "expected_source_count": 2,
            "pins": plan.pins.model_copy(
                update={"prior_declarations": _prior_pins(tmp_path, _declaration_dump(layer)).declarations}
            ),
        }
    )
    evidence = _snapshot_publication_witness(plan, SliceSelection(source=RETAINED_ID))
    assert evidence["source_count"] == 2
    assert evidence["witness"] == "check-only against the prior release's sealed state"

    pending_file = checkout / "uncommitted.txt"
    pending_file.write_text("pending change")
    with pytest.raises(ValueError, match="publishing checkout is dirty"):
        _snapshot_publication_witness(plan, SliceSelection(source=RETAINED_ID))
    pending_file.unlink()

    drifted = _declaration_dump(layer)
    drifted[RETAINED_ID] = {**drifted[RETAINED_ID], "dataset_revision": "2"}
    plan = plan.model_copy(
        update={"pins": plan.pins.model_copy(update={"prior_declarations": _prior_pins(tmp_path, drifted).declarations})}
    )
    with pytest.raises(ValueError, match="non-target declaration drift"):
        _snapshot_publication_witness(plan, SliceSelection(source=RETAINED_ID))


def test_recut_census_is_incremental(tmp_path, frozen_layer, deployment, monkeypatch):
    """A status-only re-cut's census is incremental: the census-inputs document covers
    the new admissions only, so the retained populations are never re-read (the
    retained population's census receipt is the prior publication's own)."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")

    served_declarations = _declaration_dump(layer)
    survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "git_revision": "c" * 40,
        "schema_sha256": "0" * 64,
        "runtime_defaults": {
            "agent": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
            "grader": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
        },
        "matrix": [
            {"backend": backend, "requirement": requirement, "support": "supported", "evidence": [], "note": ""}
            for backend in sorted({b.value for b in Backend} | {"iris"})
            for requirement in [r.value for r in Requirement]
        ],
        "deployment_limits": {},
        "deployment_classes": {},
        "sources": [],
    }
    identity_survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "fingerprints": {},
        "reviews": [],
        "groups": [],
        "judge": None,
    }
    seen_census_inputs = {}

    def query(sql: str, parameters: dict) -> dict:
        if "FROM atlas_current" in sql:
            return {"rows": [{"load_id": PRIOR_LOAD_ID}]}
        if "FROM curriculum_current" in sql:
            return {"rows": [{"load_id": PRIOR_CURRICULUM_LOAD_ID}]}
        if "FROM curriculum_loads" in sql:
            assert parameters == {"load": PRIOR_CURRICULUM_LOAD_ID}
            return {"rows": [_served_curriculum_row(tmp_path, served_declarations)]}
        if "FROM atlas_review_current" in sql:
            return {"rows": []}
        if "FROM atlas_sources" in sql:
            if "declaration->>'status'" in sql:
                return {"rows": [{"source_id": RETAINED_ID}]}
            if "source_fingerprint IS NOT NULL" in sql:
                return {"rows": []}
            if "duplicate_group IS NOT NULL" in sql:
                return {"rows": []}
            return {"rows": [{"source_id": source_id} for source_id in sorted(served_declarations)]}
        if "FROM atlas_backend_surveys" in sql:
            return {
                "rows": [
                    {
                        "survey": {key: value for key, value in survey.items() if key not in ("sources", "matrix")},
                        "survey_id": "served-survey",
                    }
                ]
            }
        if "FROM atlas_backend_sources" in sql:
            return {"rows": []}
        if "FROM atlas_backend_cells" in sql:
            return {"rows": [{"cell": cell} for cell in survey["matrix"]]}
        if "FROM atlas_identity_surveys" in sql:
            return {"rows": [{"metadata": identity_survey, "survey_id": "served-identity"}]}
        if "FROM atlas_backend_sources" in sql:
            return {"rows": []}
        if "FROM atlas_backend_cells" in sql:
            return {"rows": []}
        if "FROM atlas_duplicate_reviews" in sql:
            return {"rows": []}
        raise AssertionError(f"unexpected derivation query: {sql}")

    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))

    # Capture the census-inputs document the graph's census-inputs step seals: run the
    # step's executor directly against the sealed declarations document.
    declarations_document = {"declarations": served_declarations}
    declarations_path = tmp_path / "declarations-sealed.json"
    declarations_path.write_text(json.dumps(declarations_document, sort_keys=True))
    sealed_declarations = {
        "uri": str(declarations_path),
        "sha256": hashlib.sha256(declarations_path.read_bytes()).hexdigest(),
    }

    def fake_seal_census_inputs(
        declarations, populations, *, release_root, source_revision, executed_admission_routes=None
    ):
        seen_census_inputs["declarations"] = dict(declarations)
        seen_census_inputs["populations"] = dict(populations)
        document = {
            "kind": "atlas-population-census-inputs",
            "source_revision": source_revision,
            "rows": [
                {
                    "source_id": source_id,
                    "declaration": declarations[source_id],
                    "population_path": populations[source_id],
                }
                for source_id in sorted(declarations)
            ],
        }
        raw = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
        path = Path(release_root) / "census-inputs.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {
            "uri": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "source_count": len(document["rows"]),
        }

    monkeypatch.setattr(graph_module, "_seal_census_inputs", fake_seal_census_inputs)

    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=query,
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.recut is True
    assert plan.targets == (TARGET_ID,)

    # The graph's census-inputs step seals the incremental document: the new
    # admissions' rows only.
    lowered = release_graph(plan)
    assert lowered.stages["census_inputs"] is not None

    def read_ref_stub(ref):
        document = json.loads(Path(ref.uri).read_text())
        assert hashlib.sha256(Path(ref.uri).read_bytes()).hexdigest() == ref.sha256
        return document["declarations"]

    config_document = {
        "populations": plan.populations,
        "release_root": str(tmp_path / "release"),
        "source_revision": plan.source_revision,
        "recut": plan.recut,
        "targets": list(plan.targets),
        "declarations": sealed_declarations,
    }
    monkeypatch.setattr(graph_module, "read_ref", read_ref_stub)
    graph_module._execute_census_inputs(config_document)
    assert sorted(seen_census_inputs["declarations"]) == [TARGET_ID]
    assert sorted(seen_census_inputs["populations"]) == [TARGET_ID]


def _recut_query(tmp_path: Path, served_declarations: dict[str, dict]):
    """The applet SQL fakes for a re-cut derivation over the fixture survey documents."""
    survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "git_revision": "c" * 40,
        "schema_sha256": "0" * 64,
        "runtime_defaults": {
            "agent": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
            "grader": {
                "network": "deny",
                "cpus": 1,
                "memory_mb": 512,
                "storage_mb": 1024,
                "gpus": 0,
                "user": None,
                "startup_timeout": 60.0,
                "cleanup_timeout": 30.0,
            },
        },
        "matrix": [
            {"backend": backend, "requirement": requirement, "support": "supported", "evidence": [], "note": ""}
            for backend in sorted({b.value for b in Backend} | {"iris"})
            for requirement in [r.value for r in Requirement]
        ],
        "deployment_limits": {},
        "deployment_classes": {},
        "sources": [],
    }
    identity_survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "fingerprints": {},
        "reviews": [],
        "groups": [],
        "judge": None,
    }

    def query(sql: str, parameters: dict) -> dict:
        if "FROM atlas_current" in sql:
            return {"rows": [{"load_id": PRIOR_LOAD_ID}]}
        if "FROM curriculum_current" in sql:
            return {"rows": [{"load_id": PRIOR_CURRICULUM_LOAD_ID}]}
        if "FROM curriculum_loads" in sql:
            assert parameters == {"load": PRIOR_CURRICULUM_LOAD_ID}
            return {"rows": [_served_curriculum_row(tmp_path, served_declarations)]}
        if "FROM atlas_review_current" in sql:
            return {"rows": []}
        if "FROM atlas_sources" in sql:
            if "declaration->>'status'" in sql:
                return {"rows": [{"source_id": source_id} for source_id in sorted(served_declarations)]}
            if "source_fingerprint IS NOT NULL" in sql:
                return {"rows": []}
            if "duplicate_group IS NOT NULL" in sql:
                return {"rows": []}
            return {"rows": [{"source_id": source_id} for source_id in sorted(served_declarations)]}
        if "FROM atlas_backend_surveys" in sql:
            return {"rows": [{"survey": dict(survey), "survey_id": "served-survey"}]}
        if "FROM atlas_identity_surveys" in sql:
            return {"rows": [{"metadata": identity_survey, "survey_id": "served-identity"}]}
        if "FROM atlas_backend_sources" in sql:
            return {"rows": []}
        if "FROM atlas_backend_cells" in sql:
            return {"rows": [{"cell": cell} for cell in survey["matrix"]]}
        if "FROM atlas_duplicate_reviews" in sql:
            return {"rows": []}
        raise AssertionError(f"unexpected derivation query: {sql}")

    return query


def test_deliberate_exclusion_is_not_a_target(tmp_path, frozen_layer, deployment, monkeypatch):
    """A policy-listed deliberate exclusion is neither a target nor a removal: the
    frozen layer's re-pin is not adopted (the release keeps the served row), the
    source stays in the expected source count, and the plan records the exclusion."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")
    served_declarations = _declaration_dump(layer)

    # the frozen layer re-pins the retained source (the openswe 20261127a situation)
    drifted = layer[RETAINED_ID].declaration.model_copy(update={"dataset_id": "fixture-drifted"})
    layer[RETAINED_ID] = SimpleNamespace(info=layer[RETAINED_ID].info, declaration=drifted)

    monkeypatch.setattr(plan_derivation, "DELIBERATE_EXCLUSIONS", {RETAINED_ID: "fixture reason"})
    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=_recut_query(tmp_path, served_declarations),
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            # the catalog serves only the retained source: TARGET_ID is a genuine
            # admission, RETAINED_ID the drifted re-pin the policy excludes
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    assert plan.deliberate_exclusions == (RETAINED_ID,)
    assert plan.targets == (TARGET_ID,)
    assert plan.expected_source_count == 2


def test_served_survey_reconstruction_keyset_pages():
    """The reconstruction's fingerprint read walks the keyset pages: the first page
    binds no :after, later pages resume after the last row id, and every row lands."""
    fingerprint_rows = [{"id": f"Marin:source-{index:03d}", "source_fingerprint": None} for index in range(150)]
    calls: list[tuple[str, dict]] = []

    backend_survey = {
        "catalog_root": "s3://example/catalog",
        "snapshot_id": "assembly-served-prior-v1",
        "generated_at": "2026-11-23T00:00:00Z",
        "git_revision": "c" * 40,
        "schema_sha256": "0" * 64,
        "runtime_defaults": {},
        "matrix": [
            {"backend": backend, "requirement": requirement, "support": "supported", "evidence": [], "note": ""}
            for backend in sorted({b.value for b in Backend} | {"iris"})
            for requirement in [r.value for r in Requirement]
        ],
        "deployment_limits": {},
        "deployment_classes": {},
        "sources": [],
    }

    def query(sql: str, parameters: dict) -> dict:
        calls.append((sql, dict(parameters)))
        if "FROM atlas_backend_surveys" in sql:
            return {"rows": [{"survey": dict(backend_survey), "survey_id": "s"}]}
        if "FROM atlas_backend_sources" in sql:
            return {"rows": []}
        if "FROM atlas_backend_cells" in sql:
            return {"rows": [{"cell": cell} for cell in backend_survey["matrix"]]}
        if "FROM atlas_identity_surveys" in sql:
            return {
                "rows": [
                    {
                        "metadata": {
                            "catalog_root": "s3://example/catalog",
                            "snapshot_id": "assembly-served-prior-v1",
                            "generated_at": "2026-11-23T00:00:00Z",
                            "judge": None,
                        },
                        "survey_id": "i",
                    }
                ]
            }
        if "source_fingerprint IS NOT NULL" in sql:
            after = parameters.get("after")
            rows = [row for row in fingerprint_rows if after is None or row["id"] > after]
            return {"rows": rows[: parameters["limit"]]}
        if "FROM atlas_duplicate_reviews" in sql:
            return {"rows": []}
        if "duplicate_group IS NOT NULL" in sql:
            return {"rows": []}
        raise AssertionError(f"unexpected reconstruction query: {sql}")

    backend, identity = plan_derivation.reconstruct_prior_surveys(query, "load-1")

    fingerprint_calls = [params for sql, params in calls if "source_fingerprint IS NOT NULL" in sql]
    assert len(fingerprint_calls) == 3
    assert "after" not in fingerprint_calls[0]
    assert [params.get("after") for params in fingerprint_calls[1:]] == ["Marin:source-063", "Marin:source-127"]
    assert all(params["limit"] == 64 for params in fingerprint_calls)
    assert len(identity["fingerprints"]) == 150
    assert len(backend["matrix"]) == len(backend_survey["matrix"]) and backend["sources"] == []


def test_recut_corpus_expects_the_scoped_census(tmp_path, frozen_layer, deployment, monkeypatch):
    """The corpus step's expected source count flows from the census-inputs document:
    a re-cut's scoped document (the new admissions' rows only) and its census receipt
    (exactly those results) must satisfy the corpus stage's row checks."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")
    served_declarations = _declaration_dump(layer)

    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=_recut_query(tmp_path, served_declarations),
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )
    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.recut is True
    assert plan.targets == (TARGET_ID,)

    lowered = release_graph(plan)
    census_inputs_step = lowered.stages["census_inputs"]

    class _Ctx:
        is_fingerprint = False

        def resolved(self, handle):
            if handle is census_inputs_step:
                return SimpleNamespace(uri="census-inputs", sha256="digest", source_count=1)
            return SimpleNamespace(receipt=SimpleNamespace(model_dump=lambda mode="json": {"ok": True}))

    config = lowered.stages["corpus_assembly"].build_config(_Ctx())
    assert config["expected_sources"] == 1
    assert config["targets"] == (TARGET_ID,)


def test_recut_targets_against_the_served_state(tmp_path, frozen_layer, deployment, monkeypatch):
    """On a re-cut, targeting drifts against what is SERVED: a retained source the
    config's pinned prior documents describe staleness for (its served row matches the
    frozen layer) is not a target — the frozen layer's post-publish drift binds the
    next release, not this one."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    served_declarations = _declaration_dump(layer)
    stale_pin_dump = {
        **served_declarations,
        RETAINED_ID: {**served_declarations[RETAINED_ID], "dataset_id": "fixture-pinned-old"},
    }
    prior = _prior_pins(tmp_path, stale_pin_dump)
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")

    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=_recut_query(tmp_path, served_declarations),
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    assert plan.targets == (TARGET_ID,)
    assert RETAINED_ID not in plan.targets
    assert plan.deliberate_exclusions == ()
    assert plan.expected_source_count == 2


def test_recut_adopts_a_genuine_repin(tmp_path, frozen_layer, deployment, monkeypatch):
    """A retained source the frozen layer genuinely re-pins past its served row is a
    re-cut target: the tip is the source of truth, so the re-pin ships (its data
    stages run) while every other retained source stays cache-skipped."""
    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior, prior_snapshot_id="assembly-config-prior-snapshot-v1")
    served_declarations = _declaration_dump(layer)

    # the frozen layer re-pins the retained source past its served row
    repinned = layer[RETAINED_ID].declaration.model_copy(update={"dataset_id": "fixture-repinned"})
    layer[RETAINED_ID] = SimpleNamespace(info=layer[RETAINED_ID].info, declaration=repinned)

    monkeypatch.setattr(
        plan_derivation, "derived_contract_receipts", _contract_receipts_factory({RETAINED_ID: 2, TARGET_ID: 2})
    )
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=_recut_query(tmp_path, served_declarations),
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,), declarations=served_declarations),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    assert plan.targets == (RETAINED_ID, TARGET_ID)
    assert plan.deliberate_exclusions == ()


def test_qc_browse_exclusions_come_from_the_plan_in_slice_and_run(tmp_path):
    """The qc-browse panel count check uses one exclusion set everywhere: the plan's
    measured copy exclusions (derived against the served state), both in the run-mode
    graph inputs and in the preflight slice inputs — the slice's check therefore
    matches the real run's instead of recomputing against a different document pair."""
    plan = fixture_plan(panel_copy_exclusions=("Marin:fixture",))
    document = {"Marin:fixture": {"dataset_id": "fixture", "dataset_revision": "1", "pipeline": None}}
    raw = (json.dumps(document, sort_keys=True) + "\n").encode()
    path = tmp_path / "declarations.json"
    path.write_bytes(raw)
    ref = {"uri": str(path), "sha256": hashlib.sha256(raw).hexdigest()}

    run_inputs = graph_module._qc_browse_inputs(plan, ref)
    assert set(run_inputs["exclusions"]) == {"Marin:fixture"}

    slice_document = slice_inputs("qc_browse_plan", plan, SliceSelection())
    assert set(slice_document["exclusions"]) == {"Marin:fixture"}
    assert slice_document["expected_panels"] == run_inputs["expected_panels"] == plan.expected_panels


def test_declarations_slice_carries_the_deliberate_exclusions(monkeypatch):
    """The preflight's declarations slice runs the same carry-forward the run-mode
    stage does: an excluded source's served declaration substitutes before the drift
    check, so the slice cannot fail on a policy-listed re-pin."""
    plan = fixture_plan(deliberate_exclusions=("Marin:fixture",))
    captured = {}

    def fake_run_declarations(inputs, **kwargs):
        captured["inputs"] = inputs
        return {"source_count": 2, "targets": list(inputs.targets)}

    monkeypatch.setattr(declarations_module, "run_declarations", fake_run_declarations)
    proof = slice_runner("declarations", plan, SliceSelection())()
    assert captured["inputs"].deliberate_exclusions == ("Marin:fixture",)
    assert proof["mode"] == "dry-run"


def test_qc_browse_plan_slice_uses_the_measured_exclusions(monkeypatch):
    """The preflight's qc-browse-plan slice runs the plan's measured copy exclusions —
    the same set the run-mode graph passes — so its prior-load panel count check
    matches the real run's."""
    plan = fixture_plan(panel_copy_exclusions=("Marin:fixture",))
    captured = {}

    def fake_plan_qc_browse(inputs, **kwargs):
        captured["inputs"] = inputs
        return {"panels": [], "excluded": []}

    monkeypatch.setattr(qc_browse_stage, "plan_qc_browse", fake_plan_qc_browse)
    monkeypatch.setattr(
        preflight_slices_module.paced_query,
        "open_paced_query",
        lambda service_url, applet_id, control: (lambda sql, parameters: {"rows": []}),
    )
    proof = slice_runner("qc_browse_plan", plan, SliceSelection())()
    assert set(captured["inputs"].exclusions) == {"Marin:fixture"}
    assert captured["inputs"].expected_panels == plan.expected_panels
    assert proof["mode"] == "dry-run"


def test_derivation_binds_the_registered_difficulty_seal(tmp_path, frozen_layer, deployment, monkeypatch):
    """The registry's difficulty seal binds at derive time: the sealed plan carries the
    binding instead of leaving it for load_plan's resume-time adoption to diverge from
    the sealed bytes (the v45 plan-node refusal)."""
    registry = {"testrelease": {"uri": "gs://bucket/difficulty/release-seals/testrelease/seal.json", "sha256": "d" * 64}}
    registry_path = tmp_path / "difficulty_snapshots.json"
    registry_path.write_text(json.dumps(registry))
    monkeypatch.setattr(plan_derivation, "DIFFICULTY_SNAPSHOTS", registry_path)

    layer = _source_layer(tmp_path, (RETAINED_ID, TARGET_ID))
    prior = _prior_pins(tmp_path, _declaration_dump(layer))
    config = _config(prior)

    monkeypatch.setattr(plan_derivation, "derived_contract_receipts", _contract_receipts_factory({TARGET_ID: 2}))
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=_applet_query(PRIOR_LOAD_ID, PRIOR_CURRICULUM_LOAD_ID, [RETAINED_ID], [RETAINED_ID]),
        sources_fn=lambda: layer,
        prior_catalog_reader=lambda root, q: read_prior_catalog_state(
            root,
            q,
            catalog_factory=_catalog_factory((RETAINED_ID,)),
            receipt_keys_fn=lambda: {},
        ),
        drift_reference_fn=lambda root, revision, declared: GraderDriftReference(
            main=MainRecipeReference(revision="e" * 40, merge_base=revision),
            sources={
                source_id: SealedRecipeReference(source_id=source_id, converter_revision=revision)
                for source_id in declared
            },
        ),
    )

    plan = ReleasePlan.model_validate(derived.plan_document)
    assert plan.difficulty_snapshot is not None
    assert plan.difficulty_snapshot.sha256 == "d" * 64


def test_registry_index_pin_is_repo_relative(monkeypatch):
    """The derivation's registry-index pin carries the repo-relative path (the stage
    reads the bundled file by digest) — never the deriving machine's absolute path."""
    monkeypatch.setattr(
        "experiments.post_training.task_curation.release_stages.fingerprint_index.read_registry_document",
        lambda reference: {"TaskTrove:GAIR__OpenSWE__openswe_oss": {}},
    )
    ref = plan_derivation._read_registry_index(("TaskTrove:GAIR__OpenSWE__openswe_oss",))
    assert ref.uri == "experiments/post_training/task_curation/source_fingerprint_index.json"
    assert not ref.uri.startswith("/")
