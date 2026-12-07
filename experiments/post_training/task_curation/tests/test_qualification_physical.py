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


EMIT_WORKER = """def run_probe(request):
    task = request["task"]
    if request["mode"] == "emit-task":
        return {"task": task}
    if request["mode"] == "static":
        return {"retained": True}
    raise ValueError("Unknown mode")
"""


def observed_comparison(tmp_path, reference, physical):
    comparison = read_ref(reference)
    probe = read_ref(ArtifactRef.model_validate(comparison["current"]))
    probe["tasks"][0]["observations"] = (
        {
            "compiled_task_sha256": "a" * 64,
            "oracle": {"result_sha256": "b" * 64},
            "negative_control": {"trial": {"result_sha256": "c" * 64}},
        }
        if physical
        else {"blockers": []}
    )
    comparison["current"] = seal(str(tmp_path / "observed.json"), probe).model_dump(mode="json")
    return seal(str(tmp_path / "comparison-observed.json"), comparison)


@pytest.mark.parametrize("physical", [True, False])
def test_static_tail_change_preserves_only_observed_physical_pair(tmp_path, physical):
    repo = tmp_path / "repo"
    fixture_repo(repo)
    worker = PHYSICAL_SCRIPTS[0].replace(".", "/") + ".py"
    original = commit_file(repo, worker, EMIT_WORKER)
    source, reference, _ = recorded_comparison(tmp_path / "receipts", repo, original)
    observed = observed_comparison(tmp_path, reference, physical)
    updated = commit_file(repo, worker, EMIT_WORKER.replace('"retained": True', '"retained": False'))
    binding = physical_proofs(repo, source, observed, updated)[0]
    assert binding.scripts_sha256 != binding.current_scripts_sha256
    assert binding.revision == original and binding.comparison == observed
    assert binding.unchanged is physical
    if physical:
        assert binding.emit_scope is not None
        assert binding.emit_scope.qualified_sha256 == binding.emit_scope.current_sha256

    changed = commit_file(repo, worker, EMIT_WORKER.replace('task = request["task"]', "task = None"))
    assert not physical_proofs(repo, source, observed, changed)[0].unchanged


@pytest.mark.parametrize("module", PHYSICAL_SCRIPTS[1:])
def test_packet_and_control_changes_still_require_reverification(tmp_path, module):
    repo = tmp_path / "repo"
    fixture_repo(repo)
    original = commit_file(repo, PHYSICAL_SCRIPTS[0].replace(".", "/") + ".py", EMIT_WORKER)
    source, reference, _ = recorded_comparison(tmp_path / "receipts", repo, original)
    reference = observed_comparison(tmp_path, reference, True)
    assert physical_proofs(repo, source, reference, original)[0].emit_scope is not None
    changed = commit_file(repo, module.replace(".", "/") + ".py", "def run(request):\n    return None\n")
    assert not physical_proofs(repo, source, reference, changed)[0].unchanged


@pytest.mark.parametrize("mutation", ["generator", "local-binding"])
def test_unreachable_tail_cannot_change_python_emission_semantics(tmp_path, mutation):
    repo = tmp_path / "repo"
    fixture_repo(repo)
    worker = PHYSICAL_SCRIPTS[0].replace(".", "/") + ".py"
    text = "def normalize(task):\n    return task\n\n" + EMIT_WORKER.replace(
        'task = request["task"]', 'task = normalize(request["task"])'
    )
    original = commit_file(repo, worker, text)
    source, reference, _ = recorded_comparison(tmp_path / "receipts", repo, original)
    reference = observed_comparison(tmp_path, reference, True)
    namespace = {}
    exec(text, namespace)
    assert namespace["run_probe"]({"task": 1, "mode": "emit-task"}) == {"task": 1}
    altered = (
        text + "    yield None\n"
        if mutation == "generator"
        else text.replace('return {"retained": True}', 'normalize = None\n        return {"retained": True}')
    )
    namespace = {}
    exec(altered, namespace)
    if mutation == "generator":
        assert not isinstance(namespace["run_probe"]({"task": 1, "mode": "emit-task"}), dict)
    else:
        with pytest.raises(UnboundLocalError):
            namespace["run_probe"]({"task": 1, "mode": "emit-task"})
    updated = commit_file(repo, worker, altered)
    assert not physical_proofs(repo, source, reference, updated)[0].unchanged
