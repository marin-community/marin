# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for base-only GAIR OpenSWE openswe_oss repository Dockerfiles."""

import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.openswe_oss import checkout, repair_release

REPO_URL = "https://github.com/Zac-HD/shed.git"


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _task_row(dockerfile: str) -> dict:
    task = {
        "id": "Zac-HD__shed-91.tar.gz",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix the issue."}]},
        "source": {
            "dataset": "tasktrove-gair__openswe__openswe_oss",
            "revision": "1",
            "row": "0",
            "importer_revision": "1",
        },
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {"setup_commands": []},
        "resources": {
            "verifier": [
                {
                    "path": repair_release.REPO_DOCKERFILE_PATH,
                    "source": {"kind": "inline_file", "content_base64": base64.b64encode(dockerfile.encode()).decode()},
                }
            ]
        },
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["agentic"],
    }
    encoded = json.dumps(task)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def test_repaired_openswe_dockerfile_excludes_post_base_history_and_remote(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git("init", "-q", cwd=upstream)
    _git("config", "user.name", "Fixture", cwd=upstream)
    _git("config", "user.email", "fixture@example.org", cwd=upstream)
    _git("commit", "--allow-empty", "-qm", "v1", cwd=upstream)
    _git("tag", "-a", "v1.0", "-m", "v1.0", cwd=upstream)
    (upstream / "shed.py").write_text("x = 1\n")
    _git("add", ".", cwd=upstream)
    _git("commit", "-qm", "base", cwd=upstream)
    base = _git("rev-parse", "HEAD", cwd=upstream)

    (upstream / "shed.py").write_text("x = 2  # merged fix\n")
    _git("add", ".", cwd=upstream)
    _git("commit", "-qm", "merged fix", cwd=upstream)
    future = _git("rev-parse", "HEAD", cwd=upstream)
    fixed_blob = _git("rev-parse", "HEAD:shed.py", cwd=upstream)
    _git("tag", "v2.0", cwd=upstream)

    dockerfile = (
        "FROM alpine/git:2.49.1\n"
        "WORKDIR /context\n"
        f"RUN git clone {REPO_URL} repo && git -C repo checkout {base}\n"
        "COPY native.Dockerfile /context/Dockerfile\n"
    )
    repaired_row = repair_release.repaired_row(_task_row(dockerfile))
    assert hashlib.sha256(repaired_row["task_spec"].encode()).hexdigest() == repaired_row["task_sha256"]
    repaired_task = json.loads(repaired_row["task_spec"])
    repaired_dockerfile = base64.b64decode(
        repaired_task["resources"]["verifier"][0]["source"]["content_base64"]
    ).decode()
    (run_line,) = [line[4:] for line in repaired_dockerfile.splitlines() if line.startswith("RUN ")]

    build_dir = tmp_path / "context"
    build_dir.mkdir()
    env = {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": REPO_URL,
    }
    subprocess.run(["sh", "-c", run_line], cwd=build_dir, env=env, check=True)
    repo = build_dir / "repo"

    assert _git("rev-parse", "HEAD", cwd=repo) == base
    assert _git("remote", cwd=repo) == ""
    assert _git("tag", cwd=repo) == "v1.0"
    assert _git("rev-list", "--all", "--reflog", f"^{base}", cwd=repo) == ""
    for obj in (future, fixed_blob):
        assert subprocess.run(["git", "cat-file", "-e", obj], cwd=repo).returncode != 0


def test_repair_repository_dockerfile_fails_closed() -> None:
    with pytest.raises(ValueError, match="Expected exactly one"):
        checkout.repair_repository_dockerfile("FROM alpine/git:2.49.1\n")
    with pytest.raises(ValueError, match="still contains a git clone"):
        checkout.repair_repository_dockerfile(
            f"RUN git clone {REPO_URL} repo && git -C repo checkout {'a' * 40}\n" f"RUN git clone {REPO_URL} extra\n"
        )
