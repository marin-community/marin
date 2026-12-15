# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the post-setup Git checkout leak guard."""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics, HostImage, MachineSpec

from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.checkout_guard import checkout_leak_check_command
from taskcompendium.runtime.environment import solver_setup_commands


@dataclass(frozen=True)
class UpstreamRepo:
    path: Path
    base: str
    future: str


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _run_guard(workdir: Path) -> subprocess.CompletedProcess[str]:
    spec = MachineSpec(source=HostImage(), workdir=str(workdir))
    cmd = checkout_leak_check_command(spec, timeout=30)
    return subprocess.run(cmd.argv, cwd=cmd.cwd, capture_output=True, text=True, timeout=cmd.timeout)


def _make_clean_checkout(upstream: UpstreamRepo, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    _git("init", "-q", cwd=dest)
    _git(
        "fetch",
        "-q",
        "--no-write-fetch-head",
        "--no-recurse-submodules",
        upstream.path.as_uri(),
        f"{upstream.base}:refs/heads/base",
        cwd=dest,
    )
    _git("checkout", "-q", "--detach", upstream.base, cwd=dest)


@pytest.fixture
def upstream_repo(tmp_path: Path) -> UpstreamRepo:
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git("init", "-q", cwd=repo)
    _git("config", "user.name", "Fixture", cwd=repo)
    _git("config", "user.email", "fixture@example.org", cwd=repo)
    _git("commit", "--allow-empty", "-qm", "v1 release", cwd=repo)
    _git("tag", "-a", "v1.0", "-m", "v1.0", cwd=repo)
    (repo / "app.py").write_text("x = 1\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "base", cwd=repo)
    base = _git("rev-parse", "HEAD", cwd=repo)

    (repo / "app.py").write_text("x = 2  # reference fix\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "reference fix", cwd=repo)
    future = _git("rev-parse", "HEAD", cwd=repo)
    _git("tag", "-a", "v2.0", "-m", "v2.0 post-fix", cwd=repo)
    return UpstreamRepo(path=repo, base=base, future=future)


def test_clean_base_only_checkout_passes(tmp_path: Path, upstream_repo: UpstreamRepo) -> None:
    checkout = tmp_path / "clean"
    _make_clean_checkout(upstream_repo, checkout)
    # Match importers/swe.py which records refs/taskcompendium/base at HEAD.
    _git("update-ref", "refs/taskcompendium/base", "HEAD", cwd=checkout)

    result = _run_guard(checkout)
    assert result.returncode == 0, result.stderr


def test_non_git_workspace_passes(tmp_path: Path) -> None:
    workspace = tmp_path / "plain"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("no git here\n")

    result = _run_guard(workspace)
    assert result.returncode == 0, result.stderr


def test_full_clone_and_reset_fails_closed(tmp_path: Path, upstream_repo: UpstreamRepo) -> None:
    leaked = tmp_path / "cloned"
    _git("clone", "-q", "-o", "origin", upstream_repo.path.as_uri(), str(leaked), cwd=tmp_path)
    _git("reset", "--hard", upstream_repo.base, cwd=leaked)
    _git("remote", "remove", "origin", cwd=leaked)

    result = _run_guard(leaked)
    assert result.returncode != 0
    assert "beyond base" in result.stderr


def test_packed_unreachable_post_base_commit_fails_closed(tmp_path: Path, upstream_repo: UpstreamRepo) -> None:
    leaked = tmp_path / "packed-only"
    _git("clone", "-q", "-o", "origin", upstream_repo.path.as_uri(), str(leaked), cwd=tmp_path)
    _git("reset", "--hard", upstream_repo.base, cwd=leaked)
    _git("remote", "remove", "origin", cwd=leaked)
    # Delete tags and reflogs while leaving the post-base commit in the object store.
    _git("tag", "-d", "v2.0", cwd=leaked)
    shutil.rmtree(leaked / ".git" / "logs", ignore_errors=True)
    assert _git("rev-list", "--all", "--reflog", f"^{upstream_repo.base}", cwd=leaked) == ""
    assert subprocess.run(["git", "cat-file", "-e", upstream_repo.future], cwd=leaked).returncode == 0

    result = _run_guard(leaked)
    assert result.returncode != 0
    assert "unreachable or packed commits beyond base" in result.stderr


def test_configured_remote_fails_closed(tmp_path: Path, upstream_repo: UpstreamRepo) -> None:
    checkout = tmp_path / "with-remote"
    _make_clean_checkout(upstream_repo, checkout)
    _git("remote", "add", "origin", "https://github.com/example/repo", cwd=checkout)

    result = _run_guard(checkout)
    assert result.returncode != 0
    assert "configured remotes" in result.stderr


def test_stash_ref_fails_closed(tmp_path: Path, upstream_repo: UpstreamRepo) -> None:
    checkout = tmp_path / "with-stash"
    _make_clean_checkout(upstream_repo, checkout)
    _git("config", "user.name", "Fixture", cwd=checkout)
    _git("config", "user.email", "fixture@example.org", cwd=checkout)
    (checkout / "app.py").write_text("stashed\n")
    _git("stash", "push", "-q", cwd=checkout)

    result = _run_guard(checkout)
    assert result.returncode != 0
    assert "forbidden refs" in result.stderr


def test_solver_setup_commands_enforces_guard_for_swe_tasks_and_skips_non_swe(
    tmp_path: Path, upstream_repo: UpstreamRepo
) -> None:
    # Image-baked SWE repositories (working_directory="/testbed", no setup_commands) still run the guard.
    baked = tmp_path / "baked"
    _git("clone", "-q", upstream_repo.path.as_uri(), str(baked), cwd=tmp_path)
    _git("checkout", "-q", "--detach", upstream_repo.base, cwd=baked)

    swe_requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/testbed",
        setup_commands=(),
    )
    spec = MachineSpec(source=HostImage(), workdir=str(baked))
    results = [
        subprocess.run(cmd.argv, cwd=cmd.cwd, capture_output=True, text=True, timeout=cmd.timeout)
        for cmd in solver_setup_commands(swe_requirements, spec, timeout=30)
    ]
    assert len(results) == 1
    assert results[0].returncode != 0
    assert "configured remotes" in results[0].stderr

    # Non-SWE tasks without /testbed or git setup commands incur no extra command.
    non_swe = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
        setup_commands=(),
    )
    assert list(solver_setup_commands(non_swe, MachineSpec(source=HostImage(), workdir="/workspace"), timeout=30)) == []
