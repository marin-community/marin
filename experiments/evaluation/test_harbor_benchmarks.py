# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import json
import shutil
import subprocess
import tarfile
import uuid
from dataclasses import replace
from pathlib import Path

import pytest
from marin.execution.lazy import run
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from shellbox.requirements import machine_spec
from taskcompendium.evaluation.corpus import evaluation_cases, evaluation_protocol
from taskcompendium.evaluation.spec import AgentEpisode, EpisodeInputs, PiAgent, TerminusAgent
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import AgentMachine, GraderMachine, ScriptGrader, Source, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow

import experiments.evaluation.benchmarks.harbor as harbor_module
import experiments.post_training.task_curation.harbor_packages as packages_module
from experiments.evaluation.benchmarks.agentic import (
    BIXBENCH,
    DS_1000_MINI_200,
    DS_1000_SEABORN_DATA,
    FINANCEAGENT,
    OT_TBLITE,
    OT_TBLITE_3TRIAL,
    OT_TBLITE_SYMPY_REVISION,
    PHPSPREADSHEET_4313_PACKAGE,
    PHPSPREADSHEET_4313_TEST_BASE,
    SWEBENCH_APPLY,
    SWEBENCH_COLLECT,
    SWEBENCH_ENVIRONMENT,
    SWEBENCH_MULTILINGUAL,
    SWEBENCH_WORKSPACE,
    sources,
)
from experiments.evaluation.benchmarks.harbor import (
    ARTIFACTS,
    NODE_VERSION,
    PATCH_LARGE_FILE_BYTES,
    TMUX_INSTALL,
    WORKSPACE_TREE,
    HarborConversion,
    HarborDataset,
    PackageEdit,
    ScopedPackageEdit,
    edit_package,
    harbor_source,
    huggingface_packages,
    image_lock,
    lock_images,
    package_tests,
    pi_install,
)
from experiments.evaluation.benchmarks.swebench_pro import SWEBENCH_PRO_EDITS, TEST_WORKDIR, WORKSPACE
from experiments.post_training.task_curation.harbor_packages import (
    extract_package,
    package_archive,
    stage_archive_packages,
    stage_repository_packages,
)

IMAGE = "alexgshaw/fixture:20251031"
DIGEST = "sha256:" + "1" * 64
REVISION = "a" * 40
BIXBENCH_PACKAGE = Path(__file__).parent / "fixtures" / "harbor" / "bixbench-bix-1-q1"
# A FinanceAgent package of DCAgent/financeagent_terminal@86f788bc, with its environment's other tools left out.
FINANCEAGENT_PACKAGE = Path(__file__).parent / "fixtures" / "harbor" / "financeagent-0"
# DS-1000 package 3 of penfever/harbor-datasets@cedf53d7, with its environment and tests reduced to stubs.
DS_1000_PACKAGE = Path(__file__).parent / "fixtures" / "harbor" / "ds1000-3"


def write_package(directory: Path, config: str) -> None:
    (directory / "tests").mkdir(parents=True)
    (directory / "task.toml").write_text(config)
    (directory / "instruction.md").write_text(f"Solve {directory.name}.\n")
    (directory / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    (directory / "tests" / "test.sh").chmod(0o775)


def run_git(workspace, *args):
    return subprocess.run(["git", "-C", str(workspace), *args], check=True, capture_output=True)


def commit_verifier_fixture(workspace):
    run_git(workspace, "init", "-q")
    run_git(workspace, "add", "-A")
    run_git(workspace, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")


def test_package_archives_depend_only_on_names_contents_and_the_executable_bit(tmp_path):
    first, second = tmp_path / "first" / "task", tmp_path / "second" / "task"
    for directory in (first, second):
        write_package(directory, f'[environment]\ndocker_image = "{IMAGE}"\n')
    (second / "tests" / "test.sh").chmod(0o755)
    (second / "instruction.md").touch()

    archive = package_archive(first)
    extract_package(archive, tmp_path / "extracted")

    assert package_archive(second) == archive
    script = tmp_path / "extracted" / "tests" / "test.sh"
    assert (script.read_text(), script.stat().st_mode & 0o777) == ("echo 1 > /logs/verifier/reward.txt\n", 0o755)


def repository_archive(repository: Path, archive: Path) -> Path:
    """Write ``repository`` as a GitHub commit archive does: under one top-level directory."""
    with tarfile.open(archive, "w:gz") as tarball:
        tarball.add(repository, arcname=f"harbor-datasets-{REVISION}")
    return archive


def stage_archive(archive: Path, root: str, output: Path, selected: frozenset[str] | None) -> None:
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    with archive.open("rb") as stream:
        stage_archive_packages(stream, sha256, root, StoragePath(str(output)), selected)


@pytest.mark.parametrize("root", ["", "datasets/aime"])
def test_a_repository_archive_stages_each_package_directly_under_its_root(tmp_path, root):
    repository = tmp_path / "repository"
    packages = repository / root
    for name in ("aime_60", "aime_61"):
        write_package(packages / name, f'[environment]\ndocker_image = "{IMAGE}"\n')
    (packages / "aime_60" / "solution").mkdir()
    (packages / "aime_60" / "solution" / "solve.sh").write_text("echo 42 > /app/answer.txt\n")
    (packages / "README.md").write_text("Not a package.\n")
    write_package(repository / "elsewhere" / "nested" / "other", "")
    output = tmp_path / "staged"

    stage_archive(repository_archive(repository, tmp_path / "archive.tar.gz"), root, output, None)

    staged = {path.name: path.read_bytes() for path in (output / "tasks").iterdir()}
    assert staged == {f"{name}.tar.gz": package_archive(packages / name) for name in ("aime_60", "aime_61")}


def test_a_registry_subset_stages_only_its_selected_packages(tmp_path):
    repository = tmp_path / "repository"
    for name in ("3", "6", "11"):
        write_package(repository / "datasets" / "ds1000" / name, f'[environment]\ndocker_image = "{IMAGE}"\n')
    archive = repository_archive(repository, tmp_path / "archive.tar.gz")
    output = tmp_path / "staged"

    stage_archive(archive, "datasets/ds1000", output, frozenset({"3", "11"}))

    assert sorted(path.name for path in (output / "tasks").iterdir()) == ["11.tar.gz", "3.tar.gz"]
    with pytest.raises(ValueError, match="'12'"):
        stage_archive(archive, "datasets/ds1000", tmp_path / "other", frozenset({"3", "12"}))


def test_a_repository_archive_with_another_digest_stages_nothing(tmp_path):
    repository = tmp_path / "repository"
    write_package(repository / "aime_60", f'[environment]\ndocker_image = "{IMAGE}"\n')
    archive = repository_archive(repository, tmp_path / "archive.tar.gz")
    output = tmp_path / "staged"

    with archive.open("rb") as stream, pytest.raises(ValueError, match=r"expected 0{64}$"):
        stage_archive_packages(stream, "0" * 64, "", StoragePath(str(output)), None)

    assert not output.exists()


def test_nested_huggingface_repository_stages_packages_under_root(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    for name in ("tasks/task_001", "tasks/task_002", "other/task_003"):
        directory = repository / name
        directory.mkdir(parents=True)
        (directory / "task.toml").write_text(name)
    monkeypatch.setattr(packages_module, "git_checkout_repository", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(packages_module, "snapshot_download", lambda *_args, **_kwargs: str(repository))
    output = tmp_path / "staged"
    stage_repository_packages(
        "org/fixture",
        REVISION,
        StoragePath(str(output)),
        root="tasks",
    )
    assert sorted(path.name for path in (output / "tasks").iterdir()) == ["task_001.tar.gz", "task_002.tar.gz"]


def test_a_harbor_repository_publishes_one_agent_item_per_package(tmp_path, local_graph, monkeypatch):
    repository = tmp_path / "repository"
    write_package(
        repository / "count-lines",
        "[agent]\ntimeout_sec = 900.0\n[verifier]\ntimeout_sec = 120.0\n"
        f'[environment]\ndocker_image = "{IMAGE}"\ncpus = 2\nmemory_mb = 4096\nallow_internet = false\n',
    )
    (repository / "README.md").write_text("Not a package.\n")

    def snapshot(repo, *, repo_type, revision, local_dir):
        assert (repo, repo_type, revision) == ("org/fixture", "dataset", REVISION)
        shutil.copytree(repository, local_dir, dirs_exist_ok=True)
        return local_dir

    monkeypatch.setattr(packages_module, "git_checkout_repository", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(packages_module, "snapshot_download", snapshot)
    root, options = local_graph
    stage_repository_packages("org/fixture", REVISION, StoragePath(str(root)))
    assert [path.name for path in (root / "tasks").iterdir()] == ["count-lines.tar.gz"]

    monkeypatch.setattr(harbor_module, "IMAGE_LOCKS", tmp_path / "locks")
    (tmp_path / "locks").mkdir()
    (tmp_path / "locks" / "fixture.json").write_text(json.dumps({IMAGE: DIGEST}))
    dataset = HarborDataset(
        recipe="fixture",
        benchmark="fixture-bench",
        title="Fixture",
        source=huggingface_packages("org/fixture", REVISION),
        version="1",
    )
    source = harbor_source(dataset, TerminusAgent())

    artifact = run(source.pipeline(source, options), max_concurrent=1)[0]

    protocol, _ = evaluation_protocol(artifact.path)
    assert (protocol.benchmark, protocol.primary_metric) == ("fixture-bench", "reward")
    [case] = evaluation_cases(artifact.path)
    assert isinstance(case.item.operation, AgentEpisode)
    assert case.item.operation.harness == TerminusAgent()
    assert case.item.episode == EpisodeInputs(agent_timeout=900, verifier_timeout=120)
    requirements = case.task.environment_requirements
    assert requirements.docker_image == f"{IMAGE}@{DIGEST}"
    assert (requirements.cpus, requirements.memory_mb, requirements.network) == (2, 4096, NetworkPolicy.DENY)
    assert isinstance(case.task.grader, ScriptGrader) and case.task.grader.placement == AgentMachine()


@pytest.mark.parametrize("canonical_patch_applies", [True, False])
def test_phpspreadsheet_verifier_restores_only_the_canonical_test_paths(tmp_path, canonical_patch_applies):
    package = tmp_path / PHPSPREADSHEET_4313_PACKAGE
    write_package(package, SWEBENCH_ENVIRONMENT)
    (package / "environment").mkdir()
    (package / "environment" / "Dockerfile").write_text(f"FROM {IMAGE}\nRUN mkdir -p /logs\n")
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    reader = Path("tests/PhpSpreadsheetTests/Reader/Ods/FormulaTranslatorTest.php")
    writer = Path("tests/PhpSpreadsheetTests/Writer/Ods/AutoFilterTest.php")
    for path in (reader, writer):
        (verifier / path).parent.mkdir(parents=True)
    (verifier / writer).write_text("original writer test\n")
    (verifier / "production.php").write_text("before\n")

    commit_verifier_fixture(verifier)
    base = run_git(verifier, "rev-parse", "HEAD").stdout.decode().strip()
    agent = tmp_path / "agent"
    shutil.copytree(verifier, agent)
    (agent / reader).write_text("solution's reader test\n")
    (agent / writer).write_text("solution's writer test\n")
    (agent / "production.php").write_text("fixed\n")
    run_git(agent, "add", "-A")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "model.patch").write_bytes(run_git(agent, "diff", "--cached", "--binary").stdout)

    test_script = package / "tests" / "test.sh"
    expected_writer = "original writer test" if canonical_patch_applies else "wrong base"
    test_script.write_text(
        f"""set -uo pipefail
LOG_FILE=$(mktemp)
exec > >(tee "$LOG_FILE") 2>&1
git checkout {PHPSPREADSHEET_4313_TEST_BASE} {writer}
git apply --verbose --reject - <<'EOF_114329324912'
diff --git a/{reader} b/{reader}
new file mode 100644
--- /dev/null
+++ b/{reader}
@@ -0,0 +1 @@
+canonical reader
diff --git a/{writer} b/{writer}
--- a/{writer}
+++ b/{writer}
@@ -1 +1 @@
-{expected_writer}
+canonical writer
EOF_114329324912
touch verifier-ran
"""
    )
    edit_package(package, SWEBENCH_MULTILINGUAL.edits)
    localized = (
        test_script.read_text()
        .replace(PHPSPREADSHEET_4313_TEST_BASE, base)
        .replace(SWEBENCH_WORKSPACE, str(verifier))
        .replace(ARTIFACTS, str(artifacts))
    )
    result = subprocess.run(["bash", "-c", localized], cwd=verifier, capture_output=True)

    assert (verifier / "production.php").read_text() == "fixed\n"
    if canonical_patch_applies:
        assert result.returncode == 0, result.stderr
        assert (verifier / "verifier-ran").exists()
        assert (verifier / reader).read_text() == "canonical reader\n"
        assert (verifier / writer).read_text() == "canonical writer\n"
    else:
        assert result.returncode == 1
        assert not (verifier / "verifier-ran").exists()
        assert not (verifier / reader).exists()
        assert (verifier / writer).read_text() == "original writer test\n"


def test_swebench_multilingual_agents_work_offline_and_their_patch_grades_on_a_networked_machine(
    tmp_path, local_graph, monkeypatch
):
    repository = tmp_path / "repository"
    package = repository / "org__repo-1"
    write_package(package, f"[verifier]\ntimeout_sec = 3000\n\n[agent]\ntimeout_sec = 3000\n\n{SWEBENCH_ENVIRONMENT}")
    (package / "environment").mkdir()
    dockerfile = f"FROM {IMAGE}\n\nWORKDIR /testbed\n\nRUN mkdir -p /logs\n"
    (package / "environment" / "Dockerfile").write_text(dockerfile)
    test_script = 'LOG_FILE=$(mktemp)\nexec > >(tee "$LOG_FILE") 2>&1\necho 1 > /logs/verifier/reward.txt\n'
    (package / "tests" / "test.sh").write_text(test_script)

    def snapshot(repo, *, repo_type, revision, local_dir):
        shutil.copytree(repository, local_dir, dirs_exist_ok=True)
        return local_dir

    monkeypatch.setattr(packages_module, "git_checkout_repository", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(packages_module, "snapshot_download", snapshot)
    root, options = local_graph
    stage_repository_packages("org/fixture", REVISION, StoragePath(str(root)))
    monkeypatch.setattr(harbor_module, "IMAGE_LOCKS", tmp_path / "locks")
    (tmp_path / "locks").mkdir()
    (tmp_path / "locks" / "fixture.json").write_text(json.dumps({IMAGE: DIGEST}))
    dataset = replace(SWEBENCH_MULTILINGUAL, recipe="fixture", source=huggingface_packages("org/fixture", REVISION))
    source = harbor_source(dataset, TerminusAgent())

    artifact = run(source.pipeline(source, options), max_concurrent=1)[0]

    [case] = evaluation_cases(artifact.path)
    assert case.task.environment_requirements.network == NetworkPolicy.DENY
    grader = case.task.grader
    assert isinstance(grader, ScriptGrader) and isinstance(grader.placement, GraderMachine)
    assert grader.placement.environment.network == NetworkPolicy.ALLOW
    assert grader.placement.collect

    def files(build):
        return {file.path: base64.b64decode(file.source.content_base64).decode() for file in build.files}

    pinned = dockerfile.replace(IMAGE, f"{IMAGE}@{DIGEST}")
    assert files(grader.placement.environment.docker_build)["Dockerfile"] == pinned
    [verifier_script] = [
        base64.b64decode(resource.source.content_base64).decode()
        for resource in case.task.resources.verifier
        if resource.path == "test.sh"
    ]
    assert verifier_script == test_script.replace("2>&1\n", f"2>&1\n\n{SWEBENCH_APPLY}", 1)


def test_swebench_multilingual_patches_carry_the_agents_changes_except_large_new_files(tmp_path):
    image = tmp_path / "image"
    image.mkdir()

    (image / "tracked.txt").write_text("a\n")
    (image / "deleted.txt").write_text("gone\n")
    commit_verifier_fixture(image)
    (image / "built.txt").write_text("left untracked by the image\n")
    # The image build records the workspace, untracked files included, as a git tree.
    run_git(image, "add", "-A")
    tree = run_git(image, "write-tree")
    run_git(image, "reset", "-q")
    (tmp_path / "tree").write_bytes(tree.stdout)
    agent, verifier = tmp_path / "agent", tmp_path / "verifier"
    shutil.copytree(image, agent)
    shutil.copytree(image, verifier)
    (agent / "tracked.txt").write_text("a\nb\n")
    (agent / "deleted.txt").unlink()
    (agent / "built.txt").write_text("changed\n")
    (agent / "new file.bin").write_bytes(bytes(range(256)) * 16)
    run_git(agent, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "the agent commits")
    (agent / "core").write_bytes(b"\0" * (PATCH_LARGE_FILE_BYTES + 1))

    def run_in(workspace, script):
        localized = (
            script.replace(WORKSPACE_TREE, str(tmp_path / "tree"))
            .replace(ARTIFACTS, str(tmp_path / "artifacts"))
            .replace(SWEBENCH_WORKSPACE, str(workspace))
        )
        subprocess.run(["bash", "-c", localized], check=True, capture_output=True)

    run_in(agent, SWEBENCH_COLLECT)
    run_in(verifier, SWEBENCH_APPLY)

    def contents(workspace):
        return {path.name: path.read_bytes() for path in workspace.iterdir() if path.is_file()}

    expected = contents(agent)
    del expected["core"]
    assert contents(verifier) == expected


@pytest.mark.parametrize(
    ("patch", "reward"),
    [(None, "1"), ("--- a/missing\n+++ b/missing\n@@ -1 +1 @@\n-x\n+y\n", None)],
    ids=["nothing-to-apply", "patch-does-not-apply"],
)
def test_swebench_pro_grading_that_cannot_apply_the_patch_leaves_no_reward(tmp_path, patch, reward):
    workspace, artifacts, verifier = tmp_path / "app", tmp_path / "artifacts", tmp_path / "verifier"
    for directory in (workspace, artifacts, verifier):
        directory.mkdir()
    subprocess.run(["git", "init", "-q", str(workspace)], check=True)
    if patch is not None:
        (artifacts / "model.patch").write_text(patch)
    # The packages' script writes its reward when it exits, however it exits.
    reward_file = verifier / "reward.txt"
    script = (
        "set -uo pipefail\n"
        f"finish() {{ [ $? -eq 0 ] && echo 1 > {reward_file} || echo 0 > {reward_file}; }}\n"
        "trap finish EXIT\n" + TEST_WORKDIR
    )
    for edit in SWEBENCH_PRO_EDITS:
        if edit.path == "tests/test.sh":
            assert script.count(edit.old) == 1
            script = script.replace(edit.old, edit.new)
    localized = script.replace(ARTIFACTS, str(artifacts)).replace(WORKSPACE, str(workspace))

    subprocess.run(["bash", "-c", localized], capture_output=True)

    assert (reward_file.read_text().strip() if reward_file.exists() else None) == reward


def test_a_package_keeps_separate_agent_and_verifier_resources(tmp_path):
    directory = tmp_path / "package"
    write_package(
        directory,
        f'[verifier]\nenvironment_mode = "separate"\n[verifier.environment]\ndocker_image = "{IMAGE}"\n'
        "cpus = 4\nmemory_mb = 8192\nstorage_mb = 20480\n"
        f'[environment]\ndocker_image = "{IMAGE}"\ncpus = 2\nmemory_mb = 4096\n',
    )
    row = RawRow(
        id="row",
        data={"name": "package", "archive": package_archive(directory)},
        source=Source(dataset="fixture", revision=REVISION, row="package", importer_revision="1"),
    )

    task = HarborConversion(package_tests, {IMAGE: DIGEST})(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert isinstance(task.grader, ScriptGrader) and isinstance(task.grader.placement, GraderMachine)
    agent = machine_spec(task.environment_requirements)
    verifier = machine_spec(task.grader.placement.environment)
    assert (agent.cpus, agent.memory_mb, agent.storage_mb) == (2, 4096, None)
    assert (verifier.cpus, verifier.memory_mb, verifier.storage_mb) == (4, 8192, 20480)


def test_a_judged_answer_file_ignores_the_size_of_the_verifier_it_replaces(tmp_path):
    directory = tmp_path / "bix-1-q1"
    shutil.copytree(BIXBENCH_PACKAGE, directory)
    config = directory / "task.toml"
    config.write_text(
        config.read_text().replace("[verifier]\n", '[verifier]\nenvironment_mode = "separate"\n', 1)
        + f'\n[verifier.environment]\ndocker_image = "{IMAGE}"\nmemory_mb = 1048576\n'
    )
    row = RawRow(
        "tasks/bix-1-q1.tar.gz:0",
        Source(dataset="bixbench", revision=REVISION, row="tasks/bix-1-q1.tar.gz:0", importer_revision="1"),
        {"name": "bix-1-q1", "archive": package_archive(directory)},
    )

    task = HarborConversion(BIXBENCH.rule, image_lock(BIXBENCH.recipe) | {IMAGE: DIGEST})(
        row, ConversionContext({}, None)
    )

    assert isinstance(task, TaskSpec)


def test_job_settings_publish_three_trials_with_replaced_timeouts_and_pi_in_the_image(
    tmp_path, local_graph, monkeypatch
):
    repository = tmp_path / "repository"
    write_package(
        repository / "function-call",
        f'[agent]\ntimeout_sec = 3000.0\n[verifier]\ntimeout_sec = 120.0\n[environment]\ndocker_image = "{IMAGE}"\n',
    )

    def snapshot(repo, *, repo_type, revision, local_dir):
        shutil.copytree(repository, local_dir, dirs_exist_ok=True)
        return local_dir

    monkeypatch.setattr(packages_module, "git_checkout_repository", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(packages_module, "snapshot_download", snapshot)
    root, options = local_graph
    stage_repository_packages("org/fixture", REVISION, StoragePath(str(root)))
    monkeypatch.setattr(harbor_module, "IMAGE_LOCKS", tmp_path / "locks")
    (tmp_path / "locks").mkdir()
    (tmp_path / "locks" / "fixture.json").write_text(json.dumps({IMAGE: DIGEST}))
    dataset = HarborDataset(
        recipe="fixture",
        benchmark="fixture-bench",
        title="Fixture",
        source=huggingface_packages("org/fixture", REVISION),
        version="1",
    )
    pi = PiAgent(version="0.87.0")
    job = JobSettings(agent_timeout=1800, verifier_timeout=300, agent_install=pi_install(pi))
    source = harbor_source(dataset, pi, trials=3, job=job)

    artifact = run(source.pipeline(source, options), max_concurrent=1)[0]

    protocol, _ = evaluation_protocol(artifact.path)
    assert protocol.trials.count == 3
    [case] = evaluation_cases(artifact.path)
    assert isinstance(case.item.operation, AgentEpisode) and case.item.episode is not None
    limits = case.item.operation.limits_for(case.item.episode)
    assert (limits.total_turn_timeout, limits.verifier_timeout) == (1800, 300)
    build = case.task.environment_requirements.docker_build
    assert build is not None
    [dockerfile] = build.files
    assert base64.b64decode(dockerfile.source.content_base64).decode() == f"FROM {IMAGE}@{DIGEST}\n{pi_install(pi)}"


@pytest.mark.docker
@pytest.mark.timeout(600)
@pytest.mark.parametrize(("base", "node"), [("node:18-slim", "v18."), ("debian:bookworm-slim", f"v{NODE_VERSION}")])
def test_pi_install_provides_the_pinned_pi_and_a_node_that_prefers_the_task_node(tmp_path, base, node):
    """Pi's version check passes in the built image, whose ``node`` is the task's own, else Pi's."""
    pi = PiAgent(version="0.87.0")
    (tmp_path / "Dockerfile").write_text(f"FROM {base}\n{pi_install(pi)}")
    image = f"marin-pi-install-test:{uuid.uuid4().hex}"
    subprocess.run(["docker", "build", "--tag", image, str(tmp_path)], check=True)
    try:
        versions = subprocess.run(
            ["docker", "run", "--rm", image, "/bin/sh", "-c", "pi --version && node --version"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
    finally:
        subprocess.run(["docker", "image", "rm", image], check=True)
    assert versions[0] == pi.version
    assert versions[1].startswith(node)


def test_a_package_the_schema_cannot_represent_is_an_explicit_rejection(tmp_path):
    write_package(tmp_path / "needs-gpu", f'[environment]\ndocker_image = "{IMAGE}"\ngpus = 1\n')
    row = RawRow(
        "tasks/needs-gpu.tar.gz:0",
        Source(dataset="org/fixture", revision=REVISION, row="tasks/needs-gpu.tar.gz:0", importer_revision="1"),
        {"name": "needs-gpu", "archive": package_archive(tmp_path / "needs-gpu")},
    )

    rejection = HarborConversion(package_tests, {IMAGE: DIGEST})(row, ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (ImportFailureKind.UNSUPPORTED, "harbor_feature")
    assert "GPUs" in rejection.detail


def test_bixbench_grades_its_host_judged_packages_on_the_host_with_the_locked_image():
    """The package's shared verifier reads the host's judge key, which only a host-side rule can supply."""
    row = RawRow(
        "tasks/bix-1-q1.tar.gz:0",
        Source(dataset="bixbench", revision=REVISION, row="tasks/bix-1-q1.tar.gz:0", importer_revision="1"),
        {"name": "bix-1-q1", "archive": package_archive(BIXBENCH_PACKAGE)},
    )
    lock = image_lock(BIXBENCH.recipe)

    rejection = HarborConversion(package_tests, lock)(row, ConversionContext({}, None))
    task = HarborConversion(BIXBENCH.rule, lock)(row, ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection) and "OPENAI_API_KEY" in rejection.detail
    assert isinstance(task, TaskSpec)
    assert isinstance(task.grader, VerifyitGrader) and task.grader.placement is None
    assert task.output_paths == ("/workspace/answer.txt",)


def test_financeagent_images_install_the_openai_sdk_in_place_of_litellm():
    row = RawRow(
        "financeagent-0",
        Source(dataset="financeagent", revision=REVISION, row="financeagent-0", importer_revision="1"),
        {"name": "financeagent-0", "archive": package_archive(FINANCEAGENT_PACKAGE)},
    )
    convert = harbor_source(FINANCEAGENT, TerminusAgent()).config.recipe.convert

    task = convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    build = task.environment_requirements.docker_build
    assert build is not None
    files = {resource.path: base64.b64decode(resource.source.content_base64).decode() for resource in build.files}
    assert [path for path, text in files.items() if "litellm" in text.lower()] == []
    assert "openai==" in files["Dockerfile"]
    assert "OpenAI(api_key=api_key).chat.completions.create(" in files["retrieve_information.py"]


@pytest.mark.parametrize(
    "source",
    [source for source in sources() if source.info.upstream_dataset == DS_1000_MINI_200.recipe],
    ids=lambda source: source.config.protocol_name,
)
def test_ds_1000_runs_offline_with_tmux_and_seaborn_data_in_its_image(source):
    row = RawRow(
        "tasks/3.tar.gz:0",
        Source(dataset="ds-1000", revision=REVISION, row="tasks/3.tar.gz:0", importer_revision="1"),
        {"name": "3", "archive": package_archive(DS_1000_PACKAGE)},
    )

    task = source.config.recipe.convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.environment_requirements.network == NetworkPolicy.DENY
    # Offline, Terminus cannot install tmux and seaborn cannot download its sample datasets, so the image has both.
    build = task.environment_requirements.docker_build
    assert build is not None
    [dockerfile] = build.files
    image = base64.b64decode(dockerfile.source.content_base64).decode()
    assert DS_1000_SEABORN_DATA in image and TMUX_INSTALL in image


@pytest.mark.parametrize(
    "source",
    [source for source in sources() if source.info.upstream_dataset in (OT_TBLITE.recipe, OT_TBLITE_3TRIAL.recipe)],
    ids=lambda source: f"{source.info.upstream_dataset}:{source.config.protocol_name}",
)
def test_ot_tblite_pins_sympy_clone_only_in_sympy_bug_fix(tmp_path, source):
    sympy_package = tmp_path / "sympy-bug-fix"
    write_package(sympy_package, "[environment]\n")
    (sympy_package / "environment").mkdir()
    (sympy_package / "environment" / "Dockerfile").write_text(
        "FROM docker.io/ubuntu:22.04\n"
        "RUN git clone https://github.com/sympy/sympy.git /workdir/sympy\n"
        "RUN rm -rf /workdir/sympy/.git\n"
        "RUN /workdir/build.sh\n"
    )
    sibling_package = tmp_path / "other-task"
    write_package(sibling_package, "[environment]\n")
    (sibling_package / "environment").mkdir()
    (sibling_package / "environment" / "Dockerfile").write_text("FROM docker.io/ubuntu:22.04\nRUN echo ok\n")

    sympy_row = RawRow(
        "tasks/sympy-bug-fix.tar.gz:0",
        Source(dataset="ot-tblite", revision=REVISION, row="tasks/sympy-bug-fix.tar.gz:0", importer_revision="1"),
        {"name": "sympy-bug-fix", "archive": package_archive(sympy_package)},
    )
    sibling_row = RawRow(
        "tasks/other-task.tar.gz:0",
        Source(dataset="ot-tblite", revision=REVISION, row="tasks/other-task.tar.gz:0", importer_revision="1"),
        {"name": "other-task", "archive": package_archive(sibling_package)},
    )

    sympy_task = source.config.recipe.convert(sympy_row, ConversionContext({}, None))
    sibling_task = source.config.recipe.convert(sibling_row, ConversionContext({}, None))

    assert isinstance(sympy_task, TaskSpec) and sympy_task.environment_requirements.docker_build is not None
    assert isinstance(sibling_task, TaskSpec)
    [sympy_dockerfile] = sympy_task.environment_requirements.docker_build.files
    sympy_text = base64.b64decode(sympy_dockerfile.source.content_base64).decode()
    assert "git clone https://github.com/sympy/sympy.git" not in sympy_text
    [fetch_line] = [line for line in sympy_text.splitlines() if OT_TBLITE_SYMPY_REVISION in line]

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    subprocess.run(["git", "-C", str(upstream), "init", "-q"], check=True)
    (upstream / "marker.txt").write_text("pinned\n")
    subprocess.run(["git", "-C", str(upstream), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(upstream), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "pinned"],
        check=True,
    )
    pinned_sha = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    (upstream / "marker.txt").write_text("newer\n")
    subprocess.run(
        ["git", "-C", str(upstream), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "newer"],
        check=True,
    )
    checkout = tmp_path / "checkout"
    command = (
        fetch_line.removeprefix("RUN ")
        .replace("https://github.com/sympy/sympy.git", f"file://{upstream}")
        .replace(OT_TBLITE_SYMPY_REVISION, pinned_sha)
        .replace("/workdir/sympy", str(checkout))
    )
    subprocess.run(["bash", "-c", command], check=True)
    assert (checkout / "marker.txt").read_text() == "pinned\n"


def test_lock_images_applies_scoped_edits_and_isolates_package_named_staged(tmp_path, monkeypatch):
    staged_package = tmp_path / "staged"
    write_package(staged_package, "[environment]\n")
    (staged_package / "environment").mkdir()
    (staged_package / "environment" / "Dockerfile").write_text("FROM placeholder:1\n")
    other_package = tmp_path / "other"
    write_package(other_package, f'[environment]\ndocker_image = "{IMAGE}"\n')

    def fake_download(request, *, campaign):
        tasks = Path(request.output_path) / "tasks"
        tasks.mkdir(parents=True)
        for package in (staged_package, other_package):
            (tasks / f"{package.name}.tar.gz").write_bytes(package_archive(package))

    monkeypatch.setattr(harbor_module, "download_source", fake_download)
    monkeypatch.setattr(harbor_module, "resolve_image_digests", lambda refs: {ref: DIGEST for ref in refs})
    dataset = HarborDataset(
        recipe="fixture",
        benchmark="fixture",
        title="Fixture",
        source=huggingface_packages("org/fixture", REVISION),
        version="1",
        edits=(ScopedPackageEdit("environment/Dockerfile", "placeholder:1", "resolved:2", packages=("staged",)),),
    )

    assert lock_images(dataset) == {IMAGE: DIGEST, "resolved:2": DIGEST}


@pytest.mark.parametrize("text", ["absent", "twice"])
def test_a_package_edit_must_match_its_file_exactly_once(tmp_path, text):
    (tmp_path / "tool.py").write_text("twice\ntwice\n")

    with pytest.raises(ValueError, match="exactly once"):
        edit_package(tmp_path, (PackageEdit("tool.py", text, "new"),))
