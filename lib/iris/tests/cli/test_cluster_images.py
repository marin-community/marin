# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from iris.cli import build as image_build
from iris.cli import cluster as cluster_cli
from iris.cluster.config import (
    ControllerVmConfig,
    DefaultsConfig,
    IrisClusterConfig,
    KubernetesProviderConfig,
    WorkerConfig,
)
from rigging.provenance import Provenance


@contextlib.contextmanager
def _passthrough_checkout(repo_root: Path, *, ref: str = "HEAD"):
    del ref
    yield repo_root


def _init_fake_marin_repo(repo_root: Path) -> Path:
    """Create a minimal committed git repo with the Iris layout."""
    (repo_root / "pyproject.toml").write_text('[project]\nname = "marin"\n')
    (repo_root / "config").mkdir(parents=True)
    (repo_root / "config" / "cluster.yaml").write_text("name: test\n")
    (repo_root / "lib" / "rigging" / "src" / "rigging").mkdir(parents=True)
    (repo_root / "lib" / "rigging" / "src" / "rigging" / "__init__.py").write_text("")
    iris_root = repo_root / "lib" / "iris"
    (iris_root / "config").mkdir(parents=True)
    (iris_root / "config" / "marin.yaml").write_text("name: marin\n")
    (iris_root / "Dockerfile").write_text("FROM scratch\n")
    (iris_root / "Dockerfile.dockerignore").write_text("*\n!config/\n!lib/rigging/\n!lib/iris/config/\n")
    (iris_root / "src" / "iris" / "rpc").mkdir(parents=True)
    (iris_root / "src" / "iris" / "rpc" / "__init__.py").write_text("")
    (iris_root / "scripts").mkdir(parents=True)
    (iris_root / "scripts" / "generate_protos.py").write_text(
        "from pathlib import Path\n"
        "rpc = Path(__file__).parent.parent / 'src' / 'iris' / 'rpc'\n"
        "(rpc / 'generated_pb2.py').write_text('# generated\\n')\n"
    )

    subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo_root, check=True, capture_output=True)
    return iris_root


def _provenance(dirty: bool) -> Provenance:
    return Provenance(
        tree_hash="abc1234",
        base_commit="abc1234",
        dirty=dirty,
        branch="feature",
        built_by="tester",
    )


def _kubernetes_config() -> IrisClusterConfig:
    return IrisClusterConfig(
        controller=ControllerVmConfig(image="ghcr.io/marin-community/iris-controller:latest"),
        defaults=DefaultsConfig(
            worker=WorkerConfig(
                docker_image="ghcr.io/marin-community/iris-worker:latest",
                default_task_image="ghcr.io/marin-community/iris-task:latest",
                runtime="kubernetes",
            )
        ),
        kubernetes_provider=KubernetesProviderConfig(),
    )


def test_cluster_start_pins_latest_images_seen_by_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)
    # Untracked stray files must not produce -dirty tags or enter the build context.
    (repo_root / "config" / "stray.json").write_text("{}\n")

    expected_tree_hash = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD^{tree}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    config = _kubernetes_config()
    observed_images: list[tuple[str, str, str]] = []
    build_contexts: list[Path] = []
    real_run = subprocess.run

    class ControllerProvider:
        def start_controller(self, started_config, *, fresh=False):
            observed_images.append(
                (
                    started_config.controller.image,
                    started_config.defaults.worker.docker_image,
                    started_config.defaults.worker.default_task_image,
                )
            )
            return "https://controller.example"

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                context_dir = _buildx_context_dir(command)
                build_contexts.append(context_dir)
                assert not (context_dir / "config" / "stray.json").exists()
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(cluster_cli, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)
    monkeypatch.setattr(cluster_cli, "provider_bundle", lambda _config: SimpleNamespace(controller=ControllerProvider()))
    monkeypatch.setattr(subprocess, "run", intercept_docker)
    # This test covers image pinning; there is no controller to reach.
    monkeypatch.setattr(cluster_cli, "_wait_controller_reachable", lambda _bundle, _address: None)

    result = CliRunner().invoke(cluster_cli.cluster_start, obj={"config": config, "verbose": False})

    assert result.exit_code == 0, result.output
    assert observed_images == [
        (
            f"ghcr.io/marin-community/iris-controller:{expected_tree_hash}",
            f"ghcr.io/marin-community/iris-worker:{expected_tree_hash}-amd64",
            f"ghcr.io/marin-community/iris-task:{expected_tree_hash}",
        )
    ]
    # Controller + task share one clean checkout (each invokes buildx for scan + build).
    assert len(build_contexts) == 4
    assert len(set(build_contexts)) == 1
    assert not build_contexts[0].exists()


def test_build_image_push_does_not_publish_latest(monkeypatch):
    commands: list[list[str]] = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(image_build.subprocess, "run", run)

    with pytest.raises(image_build.click.ClickException):
        image_build.build_image(
            image_type="task",
            tag="iris-task:latest",
            push=True,
            context=None,
            platform="linux/arm64",
            provenance=_provenance(False),
        )

    assert commands == []


@pytest.mark.parametrize(
    ("platform", "expected_cache_ref"),
    [
        ("linux/amd64", "ghcr.io/marin-community/iris-cache:controller-amd64"),
        ("linux/amd64,linux/arm64", "ghcr.io/marin-community/iris-cache:controller"),
    ],
)
def test_build_image_push_accepts_qualified_tag_and_preserves_cache_scopes(
    monkeypatch, platform: str, expected_cache_ref: str
):
    commands: list[list[str]] = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(image_build, "clean_build_checkout", _passthrough_checkout)
    monkeypatch.setattr(image_build.subprocess, "run", run)

    image_build.build_image(
        image_type="controller",
        tag="ghcr.io/marin-community/iris-controller:abc1234",
        push=True,
        context=None,
        platform=platform,
        provenance=_provenance(False),
    )

    command = commands[-1]
    tag_index = command.index("-t")
    assert command[tag_index + 1] == "ghcr.io/marin-community/iris-controller:abc1234"
    cache_index = command.index("--cache-to")
    assert f"ref={expected_cache_ref}" in command[cache_index + 1]


def test_push_to_ghcr_does_not_publish_latest(monkeypatch):
    commands: list[list[str]] = []
    monkeypatch.setattr(image_build.subprocess, "run", lambda command, **_kwargs: commands.append(command))

    with pytest.raises(image_build.click.ClickException):
        image_build.push_to_ghcr("iris-task:latest")

    assert commands == []


def test_cluster_start_single_platform_task_uses_architecture_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _kubernetes_config()
    observed_task_images: list[str] = []

    class ControllerProvider:
        def start_controller(self, started_config, *, fresh=False):
            observed_task_images.append(started_config.defaults.worker.default_task_image)
            return "https://controller.example"

    @contextlib.contextmanager
    def _fake_prepare_clean_build(repo_root: Path, *, push: bool, ref: str = "HEAD", ensure_protos: bool = False):
        del push, ref, ensure_protos
        iris_root = repo_root / "lib" / "iris"
        yield image_build.CleanBuildContext(
            repo_root=repo_root,
            iris_root=iris_root,
            dockerfile_path=iris_root / "Dockerfile",
            revision_date="2026-01-01",
            provenance=_provenance(False),
        )

    monkeypatch.setattr(cluster_cli, "prepare_clean_build", _fake_prepare_clean_build)
    monkeypatch.setattr(cluster_cli, "provider_bundle", lambda _config: SimpleNamespace(controller=ControllerProvider()))
    monkeypatch.setattr(
        image_build.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    # This test covers image pinning; there is no controller to reach.
    monkeypatch.setattr(cluster_cli, "_wait_controller_reachable", lambda _bundle, _address: None)

    result = CliRunner().invoke(
        cluster_cli.cluster_start,
        ["--image-platform", "linux/amd64"],
        obj={"config": config, "verbose": False},
    )

    assert result.exit_code == 0, result.output
    assert observed_task_images == ["ghcr.io/marin-community/iris-task:abc1234-amd64"]


def test_controller_restart_rejects_prebuilt_image_missing_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _kubernetes_config()
    manifest = {
        "digest": f"sha256:{'b' * 64}",
        "manifests": [{"platform": {"os": "linux", "architecture": "amd64"}}],
    }
    monkeypatch.setattr(
        cluster_cli.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=json.dumps(manifest), stderr=""),
    )
    monkeypatch.setattr(
        cluster_cli,
        "provider_bundle",
        lambda _config: SimpleNamespace(controller=SimpleNamespace(preflight_controller=lambda _config: None)),
    )

    result = CliRunner().invoke(
        cluster_cli.controller_restart,
        ["--skip-checkpoint", "--prebuilt-tag", "abc1234"],
        obj={"config": config, "controller_url": "http://127.0.0.1:1", "verbose": False},
    )

    assert result.exit_code == 1
    assert "missing platforms: linux/arm64" in result.output


def _buildx_context_dir(command: list[str]) -> Path:
    """Return the build context path argument from a ``docker buildx build`` argv."""
    # build.py appends ``--progress plain`` after the context path when push/verbose is set.
    if len(command) >= 3 and command[-2] == "--progress":
        return Path(command[-3])
    return Path(command[-1])


@pytest.mark.parametrize("push", [False, True])
def test_build_image_uses_clean_checkout_excluding_stray_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    push: bool,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    # Drop untracked stray files inside directories included by Dockerfile.dockerignore.
    (repo_root / "config" / "stray-creds.json").write_text('{"secret": "leak"}\n')
    (repo_root / "lib" / "rigging" / "stray-secret.txt").write_text("top-secret\n")
    (iris_root / "config" / "stray-key.pem").write_text("PRIVATE KEY\n")

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    observed_contexts: list[Path] = []
    observed_revision_dates: list[str] = []

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                context_dir = _buildx_context_dir(command)
                observed_contexts.append(context_dir)
                assert context_dir != repo_root
                assert (context_dir / "config" / "cluster.yaml").exists()
                assert (context_dir / "lib" / "rigging" / "src" / "rigging" / "__init__.py").exists()
                assert (context_dir / "lib" / "iris" / "config" / "marin.yaml").exists()
                assert (context_dir / "lib" / "iris" / "Dockerfile").exists()
                assert not (context_dir / "config" / "stray-creds.json").exists()
                assert not (context_dir / "lib" / "rigging" / "stray-secret.txt").exists()
                assert not (context_dir / "lib" / "iris" / "config" / "stray-key.pem").exists()
                for idx, arg in enumerate(command):
                    if arg == "--build-arg" and command[idx + 1].startswith("IRIS_REVISION_DATE="):
                        observed_revision_dates.append(command[idx + 1].split("=", 1)[1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    image_build.build_image(
        image_type="controller",
        tag="ghcr.io/marin-community/iris-controller:abc1234",
        push=push,
        context=None,
        platform="linux/amd64",
        provenance=_provenance(False),
    )

    # push=True invokes docker buildx build twice (context scan + real build); push=False once.
    assert len(observed_contexts) == (2 if push else 1)
    assert observed_revision_dates and observed_revision_dates[0] != ""
    for context_dir in observed_contexts:
        assert not context_dir.exists()


def test_build_image_cleans_up_temp_checkout_on_docker_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    observed_contexts: list[Path] = []

    def fail_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            observed_contexts.append(_buildx_context_dir(command))
            return SimpleNamespace(returncode=1, stdout="", stderr="build boom")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_docker)

    with pytest.raises(SystemExit) as exc:
        image_build.build_image(
            image_type="worker",
            tag="iris-worker:abc1234",
            push=False,
            context=None,
            platform="linux/amd64",
            provenance=_provenance(False),
        )

    assert exc.value.code == 1
    assert len(observed_contexts) == 1
    assert not observed_contexts[0].exists()


def test_build_image_push_rejects_uncommitted_tracked_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    (repo_root / "config" / "cluster.yaml").write_text("name: modified\n")

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    docker_commands: list[list[str]] = []

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            docker_commands.append(list(command))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    with pytest.raises(image_build.click.ClickException, match="uncommitted tracked changes"):
        image_build.build_image(
            image_type="controller",
            tag="ghcr.io/marin-community/iris-controller:abc1234",
            push=True,
            context=None,
            platform="linux/amd64",
            provenance=_provenance(True),
        )

    assert docker_commands == []


def test_build_image_push_rejects_explicit_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(image_build.subprocess, "run", lambda command, **_kwargs: commands.append(command))

    with pytest.raises(image_build.click.ClickException, match="--context"):
        image_build.build_image(
            image_type="controller",
            tag="ghcr.io/marin-community/iris-controller:abc1234",
            push=True,
            context=str(tmp_path),
            platform="linux/amd64",
            provenance=_provenance(False),
        )

    assert commands == []


def test_build_image_ensure_protos_runs_in_clean_checkout_without_mutating_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    saw_generated_proto = False

    def intercept_docker(command, *args, **kwargs):
        nonlocal saw_generated_proto
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                context_dir = _buildx_context_dir(command)
                saw_generated_proto = (
                    context_dir / "lib" / "iris" / "src" / "iris" / "rpc" / "generated_pb2.py"
                ).exists()
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    image_build.build_image(
        image_type="worker",
        tag="iris-worker:abc1234",
        push=False,
        context=None,
        platform="linux/amd64",
        provenance=_provenance(False),
        ensure_protos=True,
    )

    assert saw_generated_proto
    assert not (iris_root / "src" / "iris" / "rpc" / "generated_pb2.py").exists()


def test_build_image_local_warns_and_excludes_uncommitted_tracked_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)
    expected_tree_hash = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD^{tree}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Modify a tracked file without committing.
    (repo_root / "config" / "cluster.yaml").write_text("name: uncommitted-edit\n")

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    observed_build_args: dict[str, str] = {}
    observed_tags: list[str] = []
    observed_yaml_content: list[str] = []

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                context_dir = _buildx_context_dir(command)
                observed_yaml_content.append((context_dir / "config" / "cluster.yaml").read_text())
                for idx, arg in enumerate(command):
                    if arg == "--build-arg":
                        k, v = command[idx + 1].split("=", 1)
                        observed_build_args[k] = v
                    elif arg == "-t":
                        observed_tags.append(command[idx + 1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    result = CliRunner().invoke(image_build.build_worker_image, [])

    assert result.exit_code == 0, result.output
    assert "uncommitted tracked changes" in result.output
    assert observed_yaml_content == ["name: test\n"]
    assert f"iris-worker:{expected_tree_hash}-amd64" in observed_tags
    assert all("-dirty" not in t for t in observed_tags)
    assert observed_build_args["IRIS_GIT_HASH"] == expected_tree_hash
    provenance_payload = json.loads(observed_build_args["IRIS_PROVENANCE"])
    assert provenance_payload["tree_hash"] == expected_tree_hash
    assert provenance_payload["dirty"] is False


def test_build_all_reuses_single_clean_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    observed_targets: list[str] = []
    observed_contexts: list[Path] = []

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                target_idx = command.index("--target")
                observed_targets.append(command[target_idx + 1])
                observed_contexts.append(_buildx_context_dir(command))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    image_build._build_all(push=False, platform="linux/amd64", ghcr_org="marin-community")

    assert observed_targets == ["worker", "controller", "task"]
    assert len(set(observed_contexts)) == 1
    assert observed_contexts[0] != repo_root
    assert not observed_contexts[0].exists()


def test_build_image_relative_context_regenerates_protos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "marin"
    repo_root.mkdir()
    iris_root = _init_fake_marin_repo(repo_root)

    monkeypatch.chdir(repo_root)
    monkeypatch.setattr(image_build, "find_marin_root", lambda: repo_root)
    monkeypatch.setattr(image_build, "find_iris_root", lambda: iris_root)

    real_run = subprocess.run
    observed_contexts: list[Path] = []

    def intercept_docker(command, *args, **kwargs):
        if command and command[0] == "docker":
            if len(command) >= 3 and command[1] == "buildx" and command[2] == "build":
                observed_contexts.append(_buildx_context_dir(command))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", intercept_docker)

    image_build.build_image(
        image_type="worker",
        tag="iris-worker:abc1234",
        push=False,
        context=".",
        platform="linux/amd64",
        provenance=_provenance(False),
        ensure_protos=True,
    )

    assert observed_contexts == [repo_root.resolve()]
    assert (iris_root / "src" / "iris" / "rpc" / "generated_pb2.py").exists()
