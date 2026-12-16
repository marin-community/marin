# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Environment identity, the build-and-record step, and the artifact a declaration resolves."""

import hashlib
import io
import json
import re
import shlex
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from marin.execution.lazy import run
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.local import local_runtime
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import PytestSpec

from experiments.evaluation.benchmarks.environments import MATH_GRADER, PYTHON_GRADER
from experiments.post_training.mochi_combined_105_115 import MOCHI_COMBINED_CONTROL
from experiments.post_training.task_curation.backend_routes import task_backend_routes
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.images import __main__ as images
from experiments.post_training.task_curation.images import build
from experiments.post_training.task_curation.images.build import (
    IDENTITY_CHARS,
    EnvironmentBuild,
    build_environment,
    built_environment,
    dockerfile,
    environment_artifact,
    identity_digest,
)
from experiments.post_training.task_curation.runtime_repair import (
    CURRICULUM_EASY_LOCK,
    curriculum_easy_daytona,
    reasoning_gym_daytona,
)
from experiments.post_training.task_curation.tests.image_builds import (
    COMPILED_LOCK,
    DATA_FILES,
    DATA_PATH,
    REPOSITORY,
    REQUIREMENTS,
    TOOLCHAIN_FRAGMENT,
    install_fake_archive,
    install_fake_build_tools,
    tracked_fragment,
    tracked_repository,
)


@pytest.fixture
def docker_log(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "prefix"))
    return install_fake_build_tools(tmp_path, monkeypatch)


@pytest.fixture
def repository(tmp_path):
    return tracked_repository(tmp_path)


@pytest.fixture
def fragment(repository):
    return tracked_fragment(repository)


def test_apt_packages_beyond_the_worker_image_push_an_image_and_record_its_digest(docker_log):
    environment = Environment(requirements=REQUIREMENTS, apt=("jq",))
    (built,) = run(environment_artifact(environment, REPOSITORY))
    identity = identity_digest(environment)
    tag = f"{REPOSITORY}:task-curation-env-{identity[:IDENTITY_CHARS]}"
    assert built.image == f"{REPOSITORY}@sha256:{hashlib.sha256(tag.encode()).hexdigest()}"
    assert StoragePath(built.lock_url).read_text() == COMPILED_LOCK
    assert built_environment(environment) == built
    commands = [shlex.split(line) for line in docker_log.read_text().splitlines()]
    export = next(command for command in commands if command[:2] == ["buildx", "build"])
    parameters = dict(
        option.split("=", 1)
        for option in next(arg for arg in export if arg.startswith("--output=")).removeprefix("--output=").split(",")
    )
    assert parameters["compression"] == "gzip"
    assert parameters["force-compression"] == "true"


def test_image_serialization_changes_invalidate_built_images_but_preserve_worker_environments(monkeypatch):
    worker = Environment(requirements=REQUIREMENTS)
    image = replace(worker, apt=("jq",))
    worker_identity = environment_artifact(worker).name
    image_identity = environment_artifact(image).name
    monkeypatch.setattr(build, "IMAGE_COMPRESSION", "zstd")
    assert environment_artifact(worker).name == worker_identity
    assert environment_artifact(image).name != image_identity


@pytest.mark.parametrize(
    "apt", [pytest.param((), id="no-apt"), pytest.param(("build-essential",), id="worker-image-apt")]
)
def test_a_worker_environment_records_its_lock_without_docker(docker_log, apt):
    environment = Environment(requirements=REQUIREMENTS, apt=apt)
    (built,) = run(environment_artifact(environment, REPOSITORY))
    assert built.image is None
    assert StoragePath(built.lock_url).read_text() == COMPILED_LOCK
    assert docker_log.read_text() == ""


def test_an_unchanged_environment_resolves_without_building(docker_log, monkeypatch):
    environment = Environment(requirements=REQUIREMENTS, apt=("jq",))
    (first,) = run(environment_artifact(environment, REPOSITORY))
    calls = docker_log.read_text()
    monkeypatch.setenv("PATH", "/nonexistent")
    (second,) = run(environment_artifact(environment, REPOSITORY))
    assert second.image == first.image
    assert docker_log.read_text() == calls


def test_changed_runtime_dependencies_rebuild_the_cached_lock(docker_log, monkeypatch):
    environment = Environment(requirements=REQUIREMENTS)
    (first,) = run(environment_artifact(environment, REPOSITORY))
    first_lock = StoragePath(first.lock_url).read_text()
    original = build.requires("marin-verifyit") or []
    monkeypatch.setattr(build, "requires", lambda _name: [*original, "attrs==25.3.0", 'unused-extra; extra == "math"'])
    (second,) = run(environment_artifact(environment, REPOSITORY))
    assert first.lock_url != second.lock_url
    assert StoragePath(first.lock_url).read_text() == first_lock
    second_lock = StoragePath(second.lock_url).read_text()
    assert "attrs==25.3.0" in second_lock
    assert "unused-extra" not in second_lock


@pytest.mark.integration
def test_resolved_base_lock_grades_answers_in_an_isolated_python(tmp_path):
    environment = Environment()
    built = build_environment(
        environment, EnvironmentBuild(identity_digest(environment), REPOSITORY, str(tmp_path / "environment"))
    )
    runtime = local_runtime(built.lock_url)
    runtime.ensure_built()
    spec = tmp_path / "verifier.toml"
    spec.write_text('mode = "exact"\nexpected = ["red"]\noutput = "answer.txt"\n')
    for answer, expected in (("red", 1), ("blue", 0)):
        (tmp_path / "answer.txt").write_text(answer)
        logs = tmp_path / answer
        result = subprocess.run(
            [
                str(runtime.environment.python),
                "-I",
                "-m",
                "verifyit.grade",
                str(spec),
                "--workspace",
                str(tmp_path),
                "--logs-dir",
                str(logs),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        verdict = json.loads((logs / "verdict.json").read_text())
        assert (verdict["status"], verdict["reward"]) == ("scored", expected)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda environment, _: replace(environment, requirements=("numpy==2.3.4",)), id="requirements"),
        pytest.param(lambda environment, _: replace(environment, apt=("build-essential",)), id="apt"),
        pytest.param(
            lambda environment, archive: replace(environment, files={DATA_PATH: replace(archive, member="german")}),
            id="files",
        ),
        pytest.param(
            lambda environment, _: replace(environment, dockerfile=tracked_fragment(environment.dockerfile.parent)),
            id="dockerfile",
        ),
    ],
)
def test_declaration_changes_rename_the_environment_artifact(repository, monkeypatch, change):
    archive = install_fake_archive(monkeypatch)
    plain = repository / "plain.Dockerfile"
    plain.write_text("RUN true\n")
    environment = Environment(requirements=REQUIREMENTS, files={DATA_PATH: archive}, dockerfile=plain)
    original = environment_artifact(environment).name
    assert environment_artifact(change(environment, archive)).name != original


def test_editing_a_dockerfile_fragment_renames_the_environment_artifact(fragment):
    environment = Environment(requirements=REQUIREMENTS, dockerfile=fragment)
    original = environment_artifact(environment).name
    fragment.write_text(TOOLCHAIN_FRAGMENT + "RUN touch /opt/toolchain/patched\n")
    assert environment_artifact(environment).name != original


@pytest.mark.parametrize(
    "instruction",
    ["FROM debian:bookworm", "USER 65534", "WORKDIR /lean4", "COPY lean-toolchain /lean4/", 'ENTRYPOINT ["lake"]'],
)
def test_a_dockerfile_fragment_cannot_redirect_the_generated_steps_after_it(fragment, instruction):
    fragment.write_text(TOOLCHAIN_FRAGMENT + f"# {instruction}\nRUN true \\\n    && true\n{instruction}\n")
    with pytest.raises(ValueError, match=instruction.split()[0]):
        Environment(requirements=REQUIREMENTS, dockerfile=fragment)


def test_declared_files_and_env_are_stored_for_the_worker_and_enter_the_image_before_the_lock(docker_log, monkeypatch):
    archive = install_fake_archive(monkeypatch)
    environment = Environment(
        requirements=REQUIREMENTS, apt=("jq",), files={DATA_PATH: archive}, env={"FIXTURE_DATA": "/srv/fixture"}
    )
    (built,) = run(environment_artifact(environment, REPOSITORY))
    stored = StoragePath(built.path)
    archive_bytes = (stored / "files.tar").read_bytes()
    assert json.loads((stored / "environment.json").read_text()) == {
        "files": [DATA_PATH],
        "files_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "env": {"FIXTURE_DATA": "/srv/fixture"},
    }
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as tar:
        members = {member.name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()}
    assert members == {
        f"{DATA_PATH.removeprefix('/')}/{name.removeprefix('english/')}": content for name, content in DATA_FILES.items()
    }
    lines = dockerfile(environment).splitlines()
    apt_step = next(index for index, line in enumerate(lines) if line.startswith("RUN apt-get"))
    lock_copy = next(index for index, line in enumerate(lines) if line.startswith("COPY requirements.lock"))
    files_copy = lines.index("COPY files/ /")
    assert apt_step < files_copy < lock_copy
    assert lines[files_copy + 1] == 'ENV FIXTURE_DATA="/srv/fixture"'


def test_a_worker_environment_without_files_or_env_stores_no_manifest(docker_log):
    (built,) = run(environment_artifact(Environment(requirements=REQUIREMENTS), REPOSITORY))
    assert not (StoragePath(built.path) / "environment.json").exists()


def test_an_archive_whose_bytes_differ_from_the_declared_digest_is_not_built(docker_log, monkeypatch, tmp_path):
    archive = replace(install_fake_archive(monkeypatch), sha256="0" * 64)
    environment = Environment(requirements=REQUIREMENTS, files={DATA_PATH: archive})
    with pytest.raises(ValueError, match="SHA-256"):
        build_environment(environment, EnvironmentBuild(identity_digest(environment), REPOSITORY, str(tmp_path / "out")))
    assert not (tmp_path / "out").exists()


def test_the_repository_is_where_a_build_pushes_not_identity():
    environment = Environment(requirements=REQUIREMENTS, apt=("jq",))
    assert environment_artifact(environment, "other.invalid/images").name == environment_artifact(environment).name


def test_build_from_an_untracked_dockerfile_in_a_worktree_records_the_environment(repository, docker_log, tmp_path):
    untracked = repository / "untracked.Dockerfile"
    untracked.write_text(TOOLCHAIN_FRAGMENT)
    environment = Environment(requirements=REQUIREMENTS, dockerfile=untracked)
    built = build_environment(
        environment, EnvironmentBuild(identity_digest(environment), REPOSITORY, str(tmp_path / "out"))
    )
    assert StoragePath(built.lock_url).read_text() == COMPILED_LOCK
    assert built.image is not None


def test_build_from_a_gitless_source_bundle_records_the_environment(docker_log, tmp_path):
    fragment = tmp_path / "bundle.Dockerfile"
    fragment.write_text(TOOLCHAIN_FRAGMENT)
    environment = Environment(requirements=REQUIREMENTS, dockerfile=fragment)
    built = build_environment(
        environment, EnvironmentBuild(identity_digest(environment), REPOSITORY, str(tmp_path / "out"))
    )
    assert StoragePath(built.lock_url).read_text() == COMPILED_LOCK
    assert built.image is not None


def test_an_image_build_requires_repository_credentials(docker_log, tmp_path):
    (tmp_path / "docker-config" / "config.json").write_text(json.dumps({"auths": {}}))
    environment = Environment(requirements=REQUIREMENTS, apt=("jq",))
    with pytest.raises(RuntimeError, match=re.escape("docker login registry.invalid")):
        build_environment(environment, EnvironmentBuild(identity_digest(environment), REPOSITORY, str(tmp_path / "out")))


@pytest.mark.parametrize("environment", [MATH_GRADER, PYTHON_GRADER])
def test_registered_environment_build_command_resolves_new_grader(tmp_path, monkeypatch, environment):
    install_fake_build_tools(tmp_path, monkeypatch)
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    identity = identity_digest(environment)[:IDENTITY_CHARS]
    result = CliRunner().invoke(images.main, ["--identity", identity, "--repository", REPOSITORY])
    assert result.exit_code == 0, result.output
    assert StoragePath(built_environment(environment).lock_url).read_text()


def test_frozen_reasoning_gym_image_routes_grading_to_daytona_without_changing_the_task(tmp_path):
    fixture = (
        Path(__file__).resolve().parents[4]
        / "vendor/skyrl/skyrl-train/tests/fixtures/combined_105_115_families/reasoning_gym.json"
    )
    original = TaskSpec.model_validate_json(fixture.read_text())
    revised = TaskSpec.model_validate_json(
        reasoning_gym_daytona(
            fixture.read_text(), "ghcr.io/marin-community/rl-reasoning-gym-verifier@sha256:" + "a" * 64
        )
    )
    assert revised.id == original.id and revised.context == original.context
    assert revised.resources == original.resources
    assert revised.grader.model_copy(update={"placement": original.grader.placement}) == original.grader
    assert revised.grader.timeout == 60
    sessions = MOCHI_COMBINED_CONTROL.recipe.config.to_skyrl()["environment"]["task_sessions"]
    routes = []
    for name, task in [("before", original), ("after", revised)]:
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json(), "family": "reasoning_gym"}]), path)
        routes.append(task_backend_routes(StoragePath(str(path)), sessions))
    assert routes[0]["effective"]["verifier"] == {"local": 1}
    assert routes[1]["effective"]["verifier"] == {"daytona": 1}


def test_curriculum_verifier_build_replaces_host_route_without_changing_grading(tmp_path):
    original = TaskSpec(
        id="tasktrove-curriculum_easy-fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Implement the requested function."),)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        environment_requirements=EnvironmentRequirements(
            docker_image="python:3.12.12-slim@sha256:" + "a" * 64,
            command_semantics=CommandSemantics.LINUX_PROCESS,
        ),
        grader=verifyit_package(
            PytestSpec(paths=("/tests/test_curriculum.py",), timeout=600),
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=CURRICULUM_EASY_LOCK
                )
            ),
        ).grader,
        source=Source(dataset="curriculum-easy", revision="fixture", row="0", importer_revision="1"),
    )
    build = DockerBuildContext(
        files=(inline_resource("Dockerfile", ("FROM python:3.12.12-slim@sha256:" + "b" * 64 + "\n").encode()),)
    )
    revised = TaskSpec.model_validate_json(curriculum_easy_daytona(original.model_dump_json(), build))
    assert revised.model_copy(update={"grader": original.grader}) == original
    assert revised.grader.model_copy(update={"placement": original.grader.placement}) == original.grader
    routes = []
    sessions = MOCHI_COMBINED_CONTROL.recipe.config.to_skyrl()["environment"]["task_sessions"]
    for name, task in [("before", original), ("after", revised)]:
        path = tmp_path / f"curriculum-{name}.parquet"
        pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json(), "family": "curriculum_easy"}]), path)
        routes.append(task_backend_routes(StoragePath(str(path)), sessions))
    assert routes[0]["effective"]["verifier"] == {"local": 1}
    assert routes[1]["effective"]["verifier"] == {"daytona": 1}


def test_publish_image_scans_oci_layout_before_pushing_without_marin_prefix(tmp_path, monkeypatch):
    docker_log = install_fake_build_tools(tmp_path, monkeypatch)
    monkeypatch.delenv("MARIN_PREFIX", raising=False)
    archive = install_fake_archive(monkeypatch)
    recipe = Environment(
        requirements=REQUIREMENTS,
        files={DATA_PATH: archive},
        env={"NLTK_DATA": "/srv/nltk_data"},
    )
    monkeypatch.setitem(images.IMAGE_RECIPES, "eval-mini-grader", recipe)
    events: list[str] = []

    def fake_scan(layout):
        commands = [shlex.split(line) for line in docker_log.read_text().splitlines()]
        assert any("--output=type=oci," in arg for cmd in commands for arg in cmd)
        assert not any("--output=type=registry," in arg for cmd in commands for arg in cmd)
        events.append(f"scanned:{layout.name}")

    monkeypatch.setattr(build, "scan_image_layout", fake_scan)
    output_file = tmp_path / "ref.txt"
    result = CliRunner().invoke(
        images.main,
        ["--publish-image", "eval-mini-grader", "--repository", REPOSITORY, "--output-file", str(output_file)],
    )
    assert result.exit_code == 0, result.output
    expected_tag = f"{REPOSITORY}:eval-mini-grader-{identity_digest(recipe)[:IDENTITY_CHARS]}"
    expected_ref = f"{REPOSITORY}@sha256:{hashlib.sha256(expected_tag.encode()).hexdigest()}"
    assert events == ["scanned:oci"]
    assert output_file.read_text().strip() == expected_ref
    assert result.output.strip() == expected_ref


def test_publish_image_aborts_before_push_when_scan_fails(tmp_path, monkeypatch):
    docker_log = install_fake_build_tools(tmp_path, monkeypatch)
    recipe = Environment(requirements=REQUIREMENTS)
    monkeypatch.setitem(images.IMAGE_RECIPES, "eval-mini-grader", recipe)

    def fail_scan(_layout):
        raise RuntimeError("secret found")

    monkeypatch.setattr(build, "scan_image_layout", fail_scan)
    result = CliRunner().invoke(images.main, ["--publish-image", "eval-mini-grader", "--repository", REPOSITORY])
    assert result.exit_code != 0
    commands = [shlex.split(line) for line in docker_log.read_text().splitlines()]
    assert not any("--output=type=registry," in arg for cmd in commands for arg in cmd)
