# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A corrected static route pins its archived producer, not the census recipe tip."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_taskcompendium_prebuilt
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification import FrozenDefinition
from experiments.post_training.task_curation.release_stages.reverification_plan import prepare_plan
from experiments.post_training.task_curation.tests.test_reverification_static_route import route_proof

MODULE = "experiments.post_training.task_curation.datasets.fixture"
FOLDER = Path("experiments/post_training/task_curation/datasets")
CURATION = Path("experiments/post_training/task_curation")


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def producer_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "fixture")
    git(repo, "config", "user.email", "fixture@example.org")
    files = {
        str(FOLDER / "fixture.py"): "def grade(answer):\n    return answer == 'yes'\n",
        str(CURATION / "calibration_inventory.py"): "def task_blockers(task):\n    return []\n",
        str(CURATION / "prebuilt.py"): "def import_taskcompendium_prebuilt(*args, **kwargs):\n    return None\n",
        "uv.lock": "version = 1\n",
    }
    for name, body in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal the producer")
    producer = git(repo, "rev-parse", "HEAD")
    (repo / FOLDER / "fixture.py").write_text("def grade(answer):\n    return answer == 'yes'  # tip\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Advance the tip past the producer")
    return repo, producer, git(repo, "rev-parse", "HEAD")


def test_plan_freezes_the_correction_s_sealed_producer_definition(producer_repo, tmp_path, monkeypatch):
    repo, producer, tip = producer_repo
    source_id = "Fixture:corrected"
    routed, _ = route_proof()
    actor = routed.declaration["actor_census_input"]
    binding = routed.declaration["no_oracle_static_retention"]
    sealed_old = FrozenDefinition(
        revision=producer,
        tree_sha=git(repo, "rev-parse", f"{producer}^{{tree}}"),
        definition_sha256="5" * 64,
        code=ArtifactRef(uri=f"memory://code/{producer}", sha256="4" * 64),
    )
    declaration = {"id": source_id, "actor_census_input": actor, "no_oracle_static_retention": binding}
    route_proof_ref = seal(
        str(tmp_path / "route-proof.json"),
        {
            "kind": "atlas-static-route-derived-from-ingest-v1",
            "stage": {"uri": "memory://stage", "sha256": "1" * 64},
            "admission": {"uri": "memory://admission", "sha256": "2" * 64},
            "producer_revision": sealed_old.revision,
            "producer_tree_sha": sealed_old.tree_sha,
            "producer_code": sealed_old.code.model_dump(mode="json"),
            "producer_module_sha256": "3" * 64,
            "derivation": "sealed declare stage -> admission static binding -> archived explicit producer argument",
        },
    )
    comparison_ref = seal(
        str(tmp_path / "comparison.json"),
        {
            "kind": "atlas-static-route-correction-v1",
            "comparison": {
                "source_id": source_id,
                "old_definition": sealed_old.model_dump(mode="json"),
                "current_definition": sealed_old.model_dump(mode="json"),
                "state": "MATCHED",
                "changed_tasks": [],
                "unavailable_tasks": [],
            },
            "current_input": actor,
            "route_proof": route_proof_ref.model_dump(mode="json"),
        },
    )
    source = SimpleNamespace(
        info=SimpleNamespace(id=source_id),
        declaration=SimpleNamespace(model_dump=lambda mode="json": declaration),
        status=SimpleNamespace(value="Available"),
        pipeline=import_taskcompendium_prebuilt,
        config=PrebuiltCohort(
            name="corrected",
            version="fixture-1",
            repo="open-athena/fixture-tasks",
            revision="a" * 40,
            expected_rows=1,
            intended_use=IntendedUse.TRAIN,
        ),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.release_stages.reverification_plan.all_sources",
        lambda: {source_id: source},
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.release_stages.reverification_plan.configured_sources", lambda: []
    )
    triggers = seal(
        str(tmp_path / "triggers.json"),
        {
            "drift": {
                "checks": [{"source_id": source_id, "state": "REVERIFICATION_REQUIRED", "check": "grader"}],
                "pending": [],
            }
        },
    )
    bindings = seal(
        str(tmp_path / "bindings.json"),
        {
            "census": {
                source_id: {
                    "declaration": (
                        {key: None for key in ("dataset_id", "dataset_revision", "pipeline")}
                        | {"actor_census_input": actor}
                    ),
                    "recipe_revision": tip,
                    "recipe_definition": {"module": MODULE, "symbol": "grade"},
                    "population": {"count": 1},
                    "inventory": {},
                    "derived_from": None,
                    "static_retention_binding": None,
                }
            },
            "counts": {},
            "unavailable": {},
            "qualifications": {
                source_id: {"current_input": actor, "comparison": comparison_ref.model_dump(mode="json")}
            },
        },
    )
    plan = prepare_plan(
        repo,
        triggers=triggers,
        bindings=bindings,
        artifact_root=str(tmp_path / "artifacts"),
        cluster="fixture",
        prepare_job="prepare",
        controls_job="controls",
        write=False,
    )
    assert not plan.unavailable, plan.unavailable
    selected = plan.sources[0]
    # The census recipe_revision names the later pass's tip; the corrected route binds
    # the archived producer that measured the sealed evidence, and only that triple
    # satisfies the derived-route producer binding.
    assert tip != producer
    assert selected.old_definition == sealed_old
    assert selected.static_route == route_proof_ref
