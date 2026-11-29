# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Actual driver provenance survives retries and rejects changes to executed code."""

import subprocess
from pathlib import Path

import pytest

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_physical import (
    PHYSICAL_SCRIPTS,
    physical_proofs,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    code_archive,
    definition_digest,
    git_value,
)
from experiments.post_training.task_curation.tests.reverification_fixtures import pass_evidence


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def fixture_repo(root: Path):
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "fixture@example.test")
    git(root, "config", "user.name", "Fixture")
    files = {
        "recipe.py": "def convert(row):\n    return row\n",
        "uv.lock": "version = 1\n",
        "experiments/post_training/task_curation/calibration_inventory.py": (
            "def task_blockers(task):\n    return set()\n"
        ),
        "taskcompendium/pipeline/controls.py": "def run_controls(task):\n    return task\n",
        "experiments/post_training/task_curation/ingest_stages/backend.py": (
            "from experiments.post_training.task_curation.acceptance_controls import EVAL_KEY_SPEC\n"
            "def sampled_task_controls(task):\n    return EVAL_KEY_SPEC\n"
        ),
        "experiments/post_training/task_curation/acceptance_controls.py": "EVAL_KEY_SPEC = 'old'\n",
    }
    for module in PHYSICAL_SCRIPTS:
        files[module.replace(".", "/") + ".py"] = "def run(request):\n    return request\n"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(root, "add", ".")
    git(root, "commit", "-qm", "Fixture runtime")
    revision = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", "refs/remotes/origin/main", revision)
    return revision


def commit_file(repo, name, content):
    (repo / name).write_text(content)
    git(repo, "add", name)
    git(repo, "commit", "-qm", "Change fixture")
    return git(repo, "rev-parse", "HEAD")


def recorded_comparison(root, repo, revision):
    plan_ref, _, controls_ref = pass_evidence(root, "passed")
    source = ReverificationPlan.model_validate(read_ref(plan_ref)).sources[0]
    controls = read_ref(controls_ref)
    comparison = read_ref(ArtifactRef.model_validate(controls["results"][0]["comparison"]))
    comparison["driver"] = {
        "revision": revision,
        "tree_sha": git_value(repo, "rev-parse", f"{revision}^{{tree}}"),
        "code": code_archive(repo, revision, str(root), write=False).model_dump(mode="json"),
        "execution_job": "fixture-controls",
    }
    reference = seal(str(root / "original-comparison.json"), comparison)
    controls.update(kind="atlas-definition-physical-controls-v1")
    controls["results"][0]["comparison"] = reference.model_dump(mode="json")
    return source, reference, seal(str(root / "original-controls.json"), controls)


def test_unused_acceptance_helper_does_not_replace_executed_definition_or_driver(tmp_path):
    repo = tmp_path / "repo"
    original = fixture_repo(repo)
    source, reference, _ = recorded_comparison(tmp_path / "receipts", repo, original)
    declared = definition_digest(repo, original, "recipe", "convert", "controls", qualification=True)
    executed = definition_digest(
        repo, original, "recipe", "convert", "controls", qualification=True, physical_controls=True
    )
    updated = commit_file(
        repo, "experiments/post_training/task_curation/acceptance_controls.py", "EVAL_KEY_SPEC = 'new'\n"
    )
    assert definition_digest(repo, updated, "recipe", "convert", "controls", qualification=True) != declared
    assert (
        definition_digest(repo, updated, "recipe", "convert", "controls", qualification=True, physical_controls=True)
        == executed
    )
    bindings = physical_proofs(repo, source, reference, updated)
    assert [(binding.revision, binding.task_ids, binding.unchanged) for binding in bindings] == [
        (original, ("task",), True)
    ]
    changed = commit_file(repo, "recipe.py", "def convert(row):\n    return {'changed': row}\n")
    assert (
        definition_digest(repo, changed, "recipe", "convert", "controls", qualification=True, physical_controls=True)
        != executed
    )
    worker = commit_file(repo, PHYSICAL_SCRIPTS[-1].replace(".", "/") + ".py", "def run(request):\n    return None\n")
    assert not physical_proofs(repo, source, reference, worker)[0].unchanged


def test_retry_preserves_original_driver_and_rejects_a_foreign_archive(tmp_path):
    repo = tmp_path / "repo"
    original = fixture_repo(repo)
    source, reference, controls_ref = recorded_comparison(tmp_path / "receipts", repo, original)
    updated = commit_file(
        repo, "experiments/post_training/task_curation/acceptance_controls.py", "EVAL_KEY_SPEC = 'new'\n"
    )
    retry = read_ref(reference)
    retry["driver"].update(
        revision=updated,
        tree_sha=git_value(repo, "rev-parse", f"{updated}^{{tree}}"),
        code=code_archive(repo, updated, str(tmp_path), write=False).model_dump(mode="json"),
        retry_of=controls_ref.model_dump(mode="json"),
    )
    retry["reused_current"] = {
        "controls": controls_ref.model_dump(mode="json"),
        "probe": retry["current"],
        "task_ids": ["task"],
    }
    retried = seal(str(tmp_path / "retry.json"), retry)
    bindings = physical_proofs(repo, source, retried, updated)
    assert len(bindings) == 1 and bindings[0].revision == original
    assert bindings[0].comparison == reference and bindings[0].task_ids == ("task",)
    forged = read_ref(reference)
    forged["driver"]["code"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="archive differs"):
        physical_proofs(repo, source, seal(str(tmp_path / "forged.json"), forged), updated)
