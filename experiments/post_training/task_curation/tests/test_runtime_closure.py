# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Only distributions in the executed worker's runtime closure invalidate a seal."""

import json
import subprocess
from pathlib import Path

from experiments.post_training.task_curation.release_stages.runtime_closure import closure_delta, runtime_closure


def commit(repo):
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "Fixture"], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def locked_package(name, version="1.0", *, dependencies=(), optional="", source="registry"):
    origin = '{ registry = "https://example.test/simple" }' if source == "registry" else '{ editable = "." }'
    text = f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {origin}\n'
    if dependencies:
        text += "dependencies = [" + ",".join('{ name = "' + dep + '" }' for dep in dependencies) + "]\n"
    if source == "registry":
        digest = ("b" if version == "2.0" else "a") * 64
        wheel = f'{name.replace("-", "_")}-{version}-py3-none-any.whl'
        text += f'wheels = [{{ url = "https://example.test/{wheel}", hash = "sha256:{digest}" }}]\n'
    return text + optional + "\n"


def write_locks(repo, *, unused="1.0", active="1.0", provider="1.0", gpu="1.0"):
    root = "version = 1\nrevision = 5\n" + locked_package(
        "marin-root", dependencies=("runtime-dep", "unused-dep"), source="editable"
    )
    root += locked_package("runtime-dep", active) + locked_package("unused-dep", unused)
    (repo / "uv.lock").write_text(root)
    harbor = "version = 1\nrevision = 5\n" + locked_package(
        "harbor",
        source="editable",
        optional=(
            '[package.optional-dependencies]\nruntime = [{ name = "provider-dep" }]\ngpu = [{ name = "gpu-dep" }]\n'
        ),
    )
    harbor += locked_package("provider-dep", provider) + locked_package("gpu-dep", gpu)
    (repo / "vendor/harbor/uv.lock").write_text(harbor)


def fixture_repo(repo: Path):
    repo.mkdir()
    (repo / ".python-version").write_text("3.12\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Fixture"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.test"], cwd=repo, check=True)
    root = repo / "experiments/post_training/task_curation/release_stages"
    root.mkdir(parents=True)
    (root / "definition_process.py").write_text(
        "import runtime_dep\ndef run_probe(request):\n    return runtime_dep.grade(request)\n"
    )
    (root / "reverification_packet.py").write_text(
        "import runtime_dep\ndef prepare_packet(request):\n    return runtime_dep.grade(request)\n"
    )
    (repo / "vendor/harbor").mkdir(parents=True)
    write_locks(repo)
    return commit(repo)


def test_unused_distribution_and_uninstalled_extra_changes_preserve_worker_seals(tmp_path):
    repo = tmp_path / "repo"
    old = fixture_repo(repo)
    recipe = json.dumps({"adapter": "task-spec-import"})
    previous = runtime_closure(repo, old, "controls", recipe)
    write_locks(repo, unused="2.0", gpu="2.0")
    new = commit(repo)
    current = runtime_closure(repo, new, "controls", recipe)
    delta = closure_delta(previous, current)
    assert previous[0].lock_sha256 != current[0].lock_sha256
    assert delta.unchanged and not delta.added and not delta.removed and not delta.changed
    assert {p.name for p in current[0].packages} == {"runtime-dep"}
    assert {p.name for p in current[1].packages} == {"harbor", "provider-dep"}


def test_changed_package_in_each_executed_runtime_invalidates_only_its_closure(tmp_path):
    repo = tmp_path / "repo"
    old = fixture_repo(repo)
    recipe = json.dumps({"adapter": "task-spec-import"})
    previous = runtime_closure(repo, old, "controls", recipe)
    write_locks(repo, active="2.0")
    changed = commit(repo)
    delta = closure_delta(previous, runtime_closure(repo, changed, "controls", recipe))
    assert not delta.unchanged and delta.changed == ("uv.lock:runtime-dep",)
    write_locks(repo, provider="2.0")
    changed = commit(repo)
    delta = closure_delta(previous, runtime_closure(repo, changed, "controls", recipe))
    assert not delta.unchanged and delta.changed == ("vendor/harbor/uv.lock:provider-dep",)


def test_same_version_artifact_change_and_unresolved_runtime_import_block_reuse(tmp_path):
    repo = tmp_path / "repo"
    old = fixture_repo(repo)
    recipe = json.dumps({"adapter": "task-spec-import"})
    previous = runtime_closure(repo, old, "static", recipe)
    lock = repo / "uv.lock"
    lock.write_text(
        lock.read_text().replace(
            'runtime_dep-1.0-py3-none-any.whl", hash = "sha256:' + "a" * 64,
            'runtime_dep-1.0-py3-none-any.whl", hash = "sha256:' + "c" * 64,
        )
    )
    changed = commit(repo)
    delta = closure_delta(previous, runtime_closure(repo, changed, "static", recipe))
    assert not delta.unchanged and delta.changed == ("uv.lock:runtime-dep",)
    worker = repo / "experiments/post_training/task_curation/release_stages/definition_process.py"
    worker.write_text(worker.read_text() + "\nimport unbound_runtime\n")
    changed = commit(repo)
    delta = closure_delta(previous, runtime_closure(repo, changed, "static", recipe))
    assert not delta.unchanged
    assert delta.current[0].unresolved_imports == ("unbound_runtime",)


def test_guarded_module_initialization_is_runtime_but_type_only_import_is_not(tmp_path):
    repo = tmp_path / "repo"
    fixture_repo(repo)
    worker = repo / "experiments/post_training/task_curation/release_stages/definition_process.py"
    worker.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import unused_dep\n"
        "try:\n    import runtime_dep\nexcept ImportError:\n    raise\ndef run_probe(request):\n    return None\n"
    )
    old = commit(repo)
    recipe = json.dumps({"adapter": "task-spec-import"})
    previous = runtime_closure(repo, old, "static", recipe)
    write_locks(repo, unused="2.0")
    current = runtime_closure(repo, commit(repo), "static", recipe)
    assert closure_delta(previous, current).unchanged
    assert {p.name for p in current[0].packages} == {"runtime-dep"}
    write_locks(repo, active="2.0")
    current = runtime_closure(repo, commit(repo), "static", recipe)
    assert closure_delta(previous, current).changed == ("uv.lock:runtime-dep",)
