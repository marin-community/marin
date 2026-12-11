# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from levanter.infra import docker as levanter_docker
from levanter.infra import tpus as levanter_tpus

REPO_ROOT = Path(__file__).resolve().parents[3]
TPU_DOCKER_DIR = REPO_ROOT / "lib/levanter/docker/tpu"
requires_repo_build_files = pytest.mark.skipif(
    not (TPU_DOCKER_DIR / "Dockerfile.incremental").exists() or not (REPO_ROOT / ".dockerignore").exists(),
    reason="Docker build files are only present in a repository checkout, not inside the runtime container image",
)


def _pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a Docker .dockerignore pattern to a full-path regex."""
    pattern = pattern.strip("/")
    i = 0
    parts: list[str] = ["^"]
    n = len(pattern)
    while i < n:
        if pattern[i : i + 3] == "**/":
            parts.append("(?:.*/)?")
            i += 3
        elif pattern[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _load_dockerignore_rules(path: Path) -> list[tuple[bool, re.Pattern[str]]]:
    rules: list[tuple[bool, re.Pattern[str]]] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        rules.append((negated, _pattern_to_regex(line)))
    return rules


def _is_ignored(rel_path: str, rules: list[tuple[bool, re.Pattern[str]]]) -> bool:
    """Evaluate Docker .dockerignore last-match-wins semantics with parent matching."""
    cleaned = rel_path.strip("/")
    segments = cleaned.split("/")
    prefixes = ["/".join(segments[: idx + 1]) for idx in range(len(segments))]

    ignored = False
    for negated, regex in rules:
        if any(regex.match(prefix) for prefix in prefixes):
            ignored = not negated
    return ignored


def _extract_dockerfile_context_sources(dockerfile: Path) -> list[str]:
    """Extract COPY sources and --mount=type=bind,source=... paths from a Dockerfile."""
    logical_lines: list[str] = []
    buf = ""
    for raw_line in dockerfile.read_text().splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            logical_lines.append((buf + stripped).strip())
            buf = ""
    if buf:
        logical_lines.append(buf.strip())

    sources: list[str] = []
    for line in logical_lines:
        for mount_spec in re.findall(r"--mount=(\S+)", line):
            opts = dict(item.split("=", 1) for item in mount_spec.split(",") if "=" in item)
            if opts.get("type") == "bind" and "source" in opts:
                sources.append(opts["source"])
        if line.upper().startswith(("COPY ", "ADD ")):
            tokens = line.split()[1:]
            if any(t.startswith("--from=") for t in tokens):
                continue
            positional = [t for t in tokens if not t.startswith("--")]
            sources.extend(positional[:-1])
    return sources


SENSITIVE_PATHS = [
    "gha-creds-example.json",
    "lib/levanter/config/gha-creds-example.json",
    ".config",
    "lib/levanter/.config",
    ".levanter.yaml",
    "lib/levanter/.levanter.yaml",
    ".marin.yaml",
    "lib/levanter/.marin.yaml",
    ".env",
    ".env.local",
    "lib/levanter/src/.env.local",
    ".entire/session.json",
    "lib/levanter/.entire/session.json",
    ".claude/settings.json",
    "lib/levanter/src/.claude/settings.json",
    "keys/private.pem",
    "lib/levanter/config/signing.key",
    "lib/levanter/config/gcp-credentials.json",
    "my-service-account-prod.json",
    "lib/levanter/config/id_ed25519",
]


@requires_repo_build_files
@pytest.mark.parametrize(
    "ignore_path",
    [
        TPU_DOCKER_DIR / "Dockerfile.incremental.dockerignore",
        TPU_DOCKER_DIR / "Dockerfile.base.dockerignore",
        TPU_DOCKER_DIR / "Dockerfile.cluster.dockerignore",
        REPO_ROOT / ".dockerignore",
        REPO_ROOT / "lib/levanter/.dockerignore",
    ],
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
@pytest.mark.parametrize("sensitive_path", SENSITIVE_PATHS)
def test_dockerignore_excludes_sensitive_files(ignore_path: Path, sensitive_path: str):
    rules = _load_dockerignore_rules(ignore_path)
    assert _is_ignored(sensitive_path, rules), f"{ignore_path} failed to exclude {sensitive_path}"


@requires_repo_build_files
@pytest.mark.parametrize(
    "required_path",
    [
        "uv.lock",
        "pyproject.toml",
        "config/marin.yaml",
        "infra/ci/pytest_timeout_guard.py",
        "lib/levanter/pyproject.toml",
        "lib/levanter/README.md",
        "lib/levanter/src/levanter/main/train_lm.py",
        "lib/levanter/config/gpt2_small.yaml",
        "lib/levanter/scripts/launch_tpu_tests.sh",
        "lib/levanter/tests/test_infra_docker.py",
        "lib/haliax/pyproject.toml",
        "lib/haliax/src/haliax/__init__.py",
        "lib/fray/pyproject.toml",
        "lib/fray/src/fray/__init__.py",
        "lib/zephyr/pyproject.toml",
        "lib/zephyr/src/zephyr/__init__.py",
        "lib/iris/pyproject.toml",
        "lib/iris/hatch_build.py",
        "lib/iris/src/iris/__init__.py",
        "lib/rigging/pyproject.toml",
        "lib/rigging/src/rigging/image_scan.py",
        "lib/finestore/pyproject.toml",
        "lib/finestore/src/finestore/__init__.py",
        "lib/finelog/pyproject.toml",
        "lib/finelog/src/finelog/__init__.py",
    ],
)
def test_incremental_dockerignore_admits_required_workspace_files(required_path: str):
    rules = _load_dockerignore_rules(TPU_DOCKER_DIR / "Dockerfile.incremental.dockerignore")
    assert not _is_ignored(required_path, rules), f"Dockerfile.incremental.dockerignore excluded {required_path}"


@requires_repo_build_files
@pytest.mark.parametrize(
    "unrelated_path",
    [
        "experiments/secret_experiment.py",
        "lib/marin/src/marin/foo.py",
        "scratch/notes.txt",
        "random_file_at_root.txt",
    ],
)
def test_incremental_dockerignore_denies_unrelated_paths_by_default(unrelated_path: str):
    rules = _load_dockerignore_rules(TPU_DOCKER_DIR / "Dockerfile.incremental.dockerignore")
    assert _is_ignored(unrelated_path, rules)


@requires_repo_build_files
@pytest.mark.parametrize("dockerfile_name", ["Dockerfile.incremental", "Dockerfile.base"])
def test_dockerfile_sources_exist_and_are_admitted_by_dockerignore(dockerfile_name: str):
    dockerfile = TPU_DOCKER_DIR / dockerfile_name
    ignore_file = TPU_DOCKER_DIR / f"{dockerfile_name}.dockerignore"
    rules = _load_dockerignore_rules(ignore_file)

    sources = _extract_dockerfile_context_sources(dockerfile)
    assert sources, f"Expected context sources in {dockerfile_name}"
    for source in sources:
        assert source not in {".", "./"}, f"{dockerfile_name} must not blanket-copy the repository root"
        assert (REPO_ROOT / source).exists(), f"{dockerfile_name} references missing path {source}"
        assert not _is_ignored(source, rules), f"{ignore_file.name} excludes {source} needed by {dockerfile_name}"


def test_configure_gcp_docker_passes_project_and_does_not_grant_public_access():
    commands: list[list[str]] = []
    policy_paths: list[Path] = []

    def fake_check_output(argv: list[str], **kwargs) -> bytes:
        commands.append(list(argv))
        if argv[:4] == ["gcloud", "artifacts", "repositories", "describe"]:
            err = subprocess.CalledProcessError(1, argv)
            err.output = b"NOT_FOUND"
            raise err
        if argv[:4] == ["gcloud", "artifacts", "repositories", "set-cleanup-policies"]:
            policy_arg = next(a for a in argv if a.startswith("--policy="))
            policy_path = Path(policy_arg.split("=", 1)[1])
            assert policy_path.exists()
            policy_paths.append(policy_path)
        return b""

    with (
        patch.object(sys.stdout, "isatty", return_value=False),
        patch.object(subprocess, "check_output", side_effect=fake_check_output),
    ):
        levanter_docker.configure_gcp_docker("test-project", "us-west4", "levanter")

    assert commands
    for cmd in commands:
        assert "allUsers" not in cmd, f"Public IAM grant must not be issued: {cmd}"
        assert "add-iam-policy-binding" not in cmd, f"Unexpected IAM policy binding: {cmd}"
        if cmd[:2] in (["gcloud", "artifacts"], ["gcloud", "services"]):
            assert "--project=test-project" in cmd, f"Missing --project flag in {cmd}"
    assert any(cmd[:4] == ["gcloud", "artifacts", "repositories", "create"] for cmd in commands)
    assert any(cmd == ["gcloud", "auth", "configure-docker", "--quiet", "us-west4-docker.pkg.dev"] for cmd in commands)
    assert len(policy_paths) == 1
    assert not policy_paths[0].exists(), "Temporary cleanup policy file should be deleted after use"


@pytest.mark.parametrize(
    ("image_id", "expected_auth_cmd"),
    [
        (
            "us-west4-docker.pkg.dev/my-project/levanter/levanter-dev:123",
            "gcloud auth configure-docker --quiet us-west4-docker.pkg.dev",
        ),
        ("ghcr.io/marin-community/levanter-dev:123", None),
    ],
)
def test_launch_job_configures_vm_docker_auth_for_artifact_registry(
    image_id: str,
    expected_auth_cmd: str | None,
):
    ssh_commands: list[str] = []

    def fake_check_output(argv: list[str], **kwargs) -> bytes:
        if argv[:4] == ["gcloud", "alpha", "compute", "tpus"]:
            return b'{"state": {"state": "ACTIVE"}}'
        if argv[0] == "ssh-keygen":
            return b"3072 SHA256:fakehash key (RSA)\n"
        if argv[0] == "ssh-add":
            return b"3072 SHA256:fakehash key (RSA)\n"
        return b""

    def fake_check_call(argv: tuple[str, ...], **kwargs) -> int:
        for arg in argv:
            if arg.startswith("--command="):
                ssh_commands.append(arg.removeprefix("--command="))
        return 0

    with (
        patch.object(subprocess, "check_output", side_effect=fake_check_output),
        patch.object(subprocess, "check_call", side_effect=fake_check_call),
    ):
        levanter_tpus.launch_job(
            command=["python", "-m", "levanter.main.train_lm"],
            tpu_name="test-tpu",
            tpu_type="v5litepod-4",
            capacity_type="preemptible",
            zone="us-west4-a",
            node_count=1,
            full_image_id=image_id,
            env={},
            foreground=True,
        )

    assert len(ssh_commands) == 2
    setup_cmd, run_cmd = ssh_commands
    if expected_auth_cmd is not None:
        assert expected_auth_cmd in setup_cmd
    else:
        assert "configure-docker" not in setup_cmd
    assert image_id in run_cmd
