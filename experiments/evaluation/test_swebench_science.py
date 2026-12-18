# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.importers.harbor.dockerfile import dockerfile_images
from taskcompendium.models import GraderMachine, MissingArtifactPolicy, ScriptGrader, Source
from taskcompendium.pipeline.conversion import row_task_id
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.evaluation.benchmarks import swebench_science
from experiments.evaluation.benchmarks.harbor import FULL_CONTEXT_PROTOCOL
from experiments.evaluation.preparation import prepare_evaluation
from experiments.post_training.task_curation.harbor_packages import package_archive
from experiments.post_training.task_curation.pipeline import source_recipe

# Task 002's MIT-licensed manifest and collection hook are copied from DATASET at REVISION.
FIXTURE = Path(__file__).parent / "fixtures/harbor/swebench_science"
SOURCE = Source(
    dataset=swebench_science.DATASET,
    revision=swebench_science.REVISION,
    row="tasks/task_002",
    importer_revision="test",
)


ROW = RawRow("swebench-science-002", SOURCE, {})


@pytest.fixture
def swebench_science_package(tmp_path):
    package = tmp_path / "task_002"
    tests = package / "tests"
    tests.mkdir(parents=True)
    for name in ("task.toml", "pre_artifacts.sh"):
        shutil.copyfile(FIXTURE / name, package / name)
    (package / "instruction.md").write_text("Repair the example implementation.")
    (tests / "grader.py").write_text("from private_tests import grade\ngrade()\n")
    (tests / "test.sh").write_text("exit 99\n")  # This stub must never replace the image's verifier.
    return package


def test_corpus_omits_held_pycistopic_package(tmp_path):
    [source] = swebench_science.benchmarks()[0].resolve("pi-xhigh")
    rows = []
    for name in ("task_018", "task_019", "task_020", "task_119"):
        archive = tmp_path / f"{name}.tar.gz"
        archive.write_bytes(b"package")
        rows.extend(source.config.recipe.source.read(StoragePath(str(archive)), ConversionContext({}, None)))
    assert [row["name"] for row in rows] == ["task_018", "task_020", "task_119"]


def test_corpus_sets_solver_disk_and_keeps_the_verifier_image(swebench_science_package):
    row = RawRow(
        ROW.id, SOURCE, {"name": swebench_science_package.name, "archive": package_archive(swebench_science_package)}
    )
    [source] = swebench_science.benchmarks()[0].resolve("pi-xhigh")
    task = source.config.recipe.convert(row, ConversionContext({}, None))
    build = task.environment_requirements.docker_build
    assert build is not None
    dockerfile = next(file for file in build.files if file.path == "Dockerfile")
    manifest = tomllib.loads((swebench_science_package / "task.toml").read_text())
    assert dockerfile_images(base64.b64decode(dockerfile.source.content_base64).decode()) == (
        manifest["environment"]["docker_image"].replace(":v0.1.0@", "@"),
    )
    assert isinstance(task.grader, ScriptGrader) and isinstance(task.grader.placement, GraderMachine)
    assert task.grader.placement.environment.docker_build is None
    episode = source.config.item_builder(task).episode
    assert episode is not None
    assert episode.storage_mb == 10240


def test_native_verifier_entrypoint_and_hidden_tests_remain_image_owned(swebench_science_package):
    task = swebench_science.lower_package(swebench_science_package, ROW)
    config = tomllib.loads((swebench_science_package / "task.toml").read_text())
    assert task.context.events[0].content == (swebench_science_package / "instruction.md").read_text()
    assert "network" not in task.environment_requirements.capabilities
    assert not task.resources.worker
    assert not task.resources.oracle
    assert [resource.path for resource in task.resources.verifier] == ["grader.py"]
    assert (
        base64.b64decode(task.resources.verifier[0].source.content_base64)
        == (swebench_science_package / "tests/grader.py").read_bytes()
    )
    grader = task.grader
    assert isinstance(grader, ScriptGrader)
    assert grader.argv == ("bash", "/tests/test.sh")
    assert isinstance(grader.placement, GraderMachine)
    assert grader.placement.environment.docker_image == config["verifier"]["environment"]["docker_image"].replace(
        ":v0.1.0@", "@"
    )
    assert "network" not in grader.placement.environment.capabilities
    assert len(grader.placement.artifacts) == 1
    assert grader.placement.artifacts[0].missing == MissingArtifactPolicy.ERROR


def test_unexpected_patch_artifact_is_rejected(swebench_science_package):
    package = swebench_science_package
    config = package / "task.toml"
    config.write_text(config.read_text().replace("/logs/artifacts/model.patch", "/logs/artifacts/other.patch"))
    with pytest.raises(ValueError, match=r"/logs/artifacts/model\.patch"):
        swebench_science.lower_package(package, ROW)


@pytest.mark.parametrize(
    ("baseline", "candidate", "expected_exit", "expected_reward"),
    [
        ("builds", "compile-error", 0, 0),
        ("builds", "unavailable", 127, None),
        ("compile-error", None, 1, None),
        ("builds", "still-builds", 0, 1),
    ],
)
def test_task_057_scores_only_cython_compile_failures_from_patched_source(
    tmp_path, swebench_science_package, baseline, candidate, expected_exit, expected_reward
):
    package = swebench_science_package.rename(tmp_path / "task_057")
    task = swebench_science.lower_package(package, ROW)
    repo = tmp_path / "verifier"
    source = repo / "source"
    source.mkdir(parents=True)
    program = source / "program.pyx"
    program.write_text(baseline + "\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    reward = tmp_path / "logs" / "reward.json"
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FIXTURE_REWARD": str(reward),
    }
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  setup.py)\n"
        '    case "$(cat program.pyx)" in\n'
        "      compile-error) echo 'Cython.Compiler.Errors.CompileError: program.pyx' >&2; exit 1 ;;\n"
        "      unavailable) echo 'Build interpreter is unavailable' >&2; exit 127 ;;\n"
        "    esac ;;\n"
        '  /tests/grader.py) printf \'{"reward":1}\\n\' >"$FIXTURE_REWARD" ;;\n'
        "  *) exit 99 ;;\n"
        "esac\n"
    )
    python.chmod(0o755)

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)

    git("init")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "baseline")
    patch = tmp_path / "model.patch"
    if candidate is not None:
        program.write_text(candidate + "\n")
        patch.write_bytes(git("diff").stdout)
    assert isinstance(task.grader, ScriptGrader)

    result = subprocess.run([*task.grader.argv[:-2], str(patch), str(reward)], cwd=repo, env=env, capture_output=True)

    assert result.returncode == expected_exit, result.stderr
    if expected_reward is None:
        assert not reward.exists()
    else:
        assert json.loads(reward.read_text())["reward"] == expected_reward
    if expected_reward == 0:
        assert b"Cython.Compiler.Errors.CompileError" in result.stdout


def test_native_collect_includes_committed_and_untracked_candidate_changes(tmp_path, swebench_science_package):
    package = swebench_science_package
    repo, artifacts = tmp_path / "repo", tmp_path / "artifacts"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "ENV_ARTIFACTS_PATH": str(artifacts)}

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)

    git("init")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (repo / "source.py").write_text("baseline\n")
    git("add", ".")
    git("commit", "-m", "baseline")
    baseline = git("rev-parse", "HEAD").stdout.decode().strip()
    config = package / "task.toml"
    config.write_text(config.read_text().replace("/app/task_002", str(repo)))
    task = swebench_science.lower_package(package, ROW)
    hook = task.grader.placement.collect[0]
    subprocess.run(hook.argv, env=env, check=True, capture_output=True)
    assert (artifacts / "model.patch").read_bytes() == b""
    (repo / "source.py").write_text("candidate\n")
    git("add", ".")
    git("commit", "-m", "candidate")
    (repo / "new.bin").write_bytes(b"\x00candidate\xff")
    subprocess.run(hook.argv, env=env, check=True, capture_output=True)
    git("reset", "--hard", baseline)
    git("clean", "-fd")
    git("apply", "--binary", str(artifacts / "model.patch"))
    assert (repo / "source.py").read_text() == "candidate\n"
    assert (repo / "new.bin").read_bytes() == b"\x00candidate\xff"


def test_full_context_keeps_task_ids_and_separates_corpus_identity(local_graph):
    root, options = local_graph
    (root / "tasks").mkdir()
    (root / "tasks/task_002.tar.gz").write_bytes(b"package")
    [benchmark] = swebench_science.benchmarks()
    [capped] = benchmark.resolve("pi-xhigh")
    [uncapped] = benchmark.resolve(FULL_CONTEXT_PROTOCOL)
    assert benchmark.resolve() == (capped,)
    assert row_task_id(source_recipe(capped.config.recipe, {}, None), ROW.source) == row_task_id(
        source_recipe(uncapped.config.recipe, {}, None), ROW.source
    )
    assert prepare_evaluation(capped, options).name != prepare_evaluation(uncapped, options).name
