# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for base-only swesmith-verifier-repaired-v5 checkouts."""

import base64
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.swesmith_v5 import checkout, repair_release

SAMPLE_GRADING_PY = """\
def bootstrap(pins):
    checked(
        command(
            ["git", "clone", "--no-local", "--single-branch", "--branch", "task-bug", str(repo), str(WORKSPACE)],
            cwd=TRUST,
            timeout=pins.setup_timeout,
        )
    )
    checked(git(WORKSPACE, "checkout", "-B", pins.branch, pins.bug))
    checked(git(WORKSPACE, "remote", "set-url", "origin", pins.repository))
"""


@dataclass(frozen=True)
class _Pins:
    repository: str
    bug: str
    branch: str
    setup_timeout: int = 30


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _task_row(grading_source: str) -> dict:
    encoded_py = base64.b64encode(grading_source.encode()).decode()
    task = {
        "id": "swesmith-v5-fixture",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix the bug."}]},
        "source": {"dataset": "swesmith-verifier-repaired-v5", "revision": "1", "row": "0", "importer_revision": "1"},
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {
            "command_semantics": "linux_process",
            "setup_commands": ["python3 -I -S /opt/long-loop-swe/grading.py bootstrap eyJ9"],
            "docker_build": {
                "files": [
                    {
                        "path": "Dockerfile",
                        "source": {
                            "kind": "inline_file",
                            "content_base64": (
                                base64.b64encode(
                                    f"FROM ghcr.io/example/swesmith@sha256:{'1' * 64}\nWORKDIR /testbed\n".encode()
                                ).decode()
                            ),
                        },
                    },
                    {
                        "path": repair_release.BUILD_GRADING_PATH,
                        "source": {"kind": "inline_file", "content_base64": encoded_py},
                    },
                ]
            },
        },
        "resources": {
            "verifier": [
                {
                    "path": repair_release.VERIFIER_GRADING_PATH,
                    "source": {"kind": "inline_file", "content_base64": encoded_py},
                }
            ]
        },
        "grader": {"kind": "none", "reason": "fixture"},
        "tags": ["swe-repo"],
    }
    encoded = json.dumps(task)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def test_repaired_swesmith_v5_bootstrap_drops_head_parent_and_remote(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git("init", "-q", cwd=upstream)
    _git("config", "user.name", "Fixture", cwd=upstream)
    _git("config", "user.email", "fixture@example.org", cwd=upstream)
    (upstream / "app.py").write_text("x = 1\n")
    (upstream / "test_app.py").write_text("def test_hidden(): assert True\n")
    _git("add", ".", cwd=upstream)
    _git("commit", "-qm", "reference with tests", cwd=upstream)
    parent = _git("rev-parse", "HEAD", cwd=upstream)

    (upstream / "app.py").write_text("x = 0  # bug\n")
    (upstream / "test_app.py").unlink()
    _git("add", "-A", cwd=upstream)
    _git("commit", "-qm", "inject bug and delete tests", cwd=upstream)
    bug = _git("rev-parse", "HEAD", cwd=upstream)

    bare = tmp_path / "repository.git"
    _git("init", "--bare", "-q", str(bare), cwd=tmp_path)
    _git("fetch", "-q", "--depth=2", upstream.as_uri(), bug, parent, cwd=bare)
    _git("update-ref", "refs/heads/task-bug", bug, cwd=bare)

    repaired = repair_release.repaired_row(_task_row(SAMPLE_GRADING_PY))
    assert hashlib.sha256(repaired["task_spec"].encode()).hexdigest() == repaired["task_sha256"]
    repaired_task = json.loads(repaired["task_spec"])
    repaired_script = base64.b64decode(repaired_task["resources"]["verifier"][0]["source"]["content_base64"]).decode()
    build_grading = next(
        f
        for f in repaired_task["environment_requirements"]["docker_build"]["files"]
        if f["path"] == repair_release.BUILD_GRADING_PATH
    )
    assert repaired_script == base64.b64decode(build_grading["source"]["content_base64"]).decode()

    workspace = tmp_path / "workspace"

    def git_helper(cwd: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=timeout, check=False)

    def checked(result: subprocess.CompletedProcess[bytes]) -> bytes:
        assert result.returncode == 0, result.stderr.decode()
        return result.stdout

    namespace = {"WORKSPACE": workspace, "repo": bare, "git": git_helper, "checked": checked}
    exec(repaired_script, namespace)
    namespace["bootstrap"](_Pins(repository=upstream.as_uri(), bug=bug, branch="task-branch"))

    assert _git("rev-parse", "HEAD", cwd=workspace) == bug
    assert _git("remote", cwd=workspace) == ""
    assert subprocess.run(["git", "rev-parse", "--verify", "HEAD~1"], cwd=workspace).returncode != 0
    assert subprocess.run(["git", "cat-file", "-e", parent], cwd=workspace).returncode != 0
    assert _git("rev-list", "--all", "--reflog", f"^{bug}", cwd=workspace) == ""
    assert not (workspace / "test_app.py").exists()


def test_repair_grading_script_fails_closed_on_missing_or_extra_clone() -> None:
    with pytest.raises(ValueError, match="Expected exactly one"):
        checkout.repair_grading_script("def bootstrap(pins): pass\n")
    with pytest.raises(ValueError, match="still contains a clone"):
        checkout.repair_grading_script(SAMPLE_GRADING_PY + '\n    command(["git", "clone", "x"])\n')
