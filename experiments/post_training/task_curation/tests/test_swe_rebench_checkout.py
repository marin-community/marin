# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for base-only SWE-rebench solver checkouts and fail-closed sealed lowering."""

import base64
import hashlib
import json
import os
import shlex
import subprocess
import tomllib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from experiments.post_training.task_curation.datasets.swe_rebench_v2 import checkout, repair_release, sealed

PROJECT_URL = "https://github.com/vaskoz/dailycodingproblem-go"
IMAGE = "cr.hf.co/open-athena/swe-rebench-go@sha256:" + "1" * 64


def _legacy_setup_command(base: str, url: str = PROJECT_URL) -> str:
    original = (
        f"cd / && rm -rf /testbed && mkdir -p /testbed\n"
        f"git clone -o origin {url} /testbed\n"
        f"chmod -R 777 /testbed\ncd /testbed\n"
        f"git reset --hard {base}\ngit remote remove origin"
    )
    return shlex.join(["bash", "-c", "set -eu\n" + original + "\nprintf '%s' \"done\""])


def _archived_task(base: str, *, setup_command: str | None = None) -> dict:
    setup = _legacy_setup_command(base) if setup_command is None else setup_command
    manifest = (
        'version = "1.0"\n\n'
        "[agent]\ntimeout_sec = 3000.0\nuser = \"10001\"\n\n"
        "[verifier]\ntimeout_sec = 2400.0\n\n"
        "[environment]\ncpus = 4\nmemory_mb = 8192\nstorage_mb = 10240\nworkdir = \"/testbed\"\n\n"
        "[environment.setup]\n"
        f"command = {json.dumps(setup)}\n"
        "timeout_sec = 3600.0\n"
    )
    verifier = [
        {
            "path": "task.toml",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(manifest.encode()).decode()},
        },
        {
            "path": "instruction.md",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(b"Fix day5.\n").decode()},
        },
        {
            "path": "environment/Dockerfile",
            "source": {
                "kind": "inline_file",
                "content_base64": base64.b64encode(f"FROM {IMAGE}\nWORKDIR /testbed\n".encode()).decode(),
            },
        },
        {
            "path": "tests/test.sh",
            "source": {
                "kind": "inline_file",
                "content_base64": base64.b64encode(b"#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n").decode(),
            },
        },
    ]
    return {
        "id": "swe-rebench-v2-1-repaired-fixture",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix day5."}]},
        "source": {"dataset": "fixture", "revision": "1", "row": "0", "importer_revision": "1"},
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {"setup_commands": [setup]},
        "resources": {"verifier": verifier},
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["harbor"],
    }


def _release_row(task: dict) -> dict:
    encoded = json.dumps(task)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def test_invalid_task_prevents_release_publication(tmp_path, monkeypatch):
    task = _archived_task("a" * 40)
    source = tmp_path / "source.parquet"
    destination = tmp_path / "release.parquet"
    rows = [_release_row(task), _release_row({**task, "answer_type": "unknown"})]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(repair_release, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())

    with pytest.raises(ValidationError, match="answer_type"):
        repair_release.repair_release(source, destination)

    assert not destination.exists()


def test_solver_checkout_blocks_reference_fix_and_preserves_base_ancestry(tmp_path):
    """Prove the legacy setup leaks an 889-byte reference fix blob and the repaired setup blocks all Git reads."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()

    def git(*args: str, cwd: Path = upstream) -> str:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.org")
    git("commit", "--allow-empty", "-qm", "release")
    git("tag", "-a", "v1.0", "-m", "release v1.0")
    (upstream / "README.md").write_text("base\n")
    (upstream / "link").symlink_to("README.md")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")

    # Add an exact 889-byte reference implementation file (matching the #13065 day5/problem.go repro) after base.
    day5 = upstream / "day5"
    day5.mkdir()
    reference_bytes = (b"package day5\n// reference fix\n" + b"x" * 858 + b"\n")
    assert len(reference_bytes) == 889
    (day5 / "problem.go").write_bytes(reference_bytes)
    git("add", ".")
    git("commit", "-qm", "PR #10 reference fix")
    future_commit = git("rev-parse", "HEAD")
    future_tree = git("rev-parse", "HEAD^{tree}")
    fixed_blob = git("rev-parse", "HEAD:day5/problem.go")
    git("tag", "v2.0-later")

    task = _archived_task(base)
    env_base = {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": PROJECT_URL,
    }

    # 1. Confirm the legacy setup actually exposes the 889-byte reference blob in Git history.
    leaked_checkout = tmp_path / "leaked"
    legacy_cmd = task["environment_requirements"]["setup_commands"][0].replace("/testbed", '"$CHECKOUT"')
    subprocess.run(["sh", "-c", legacy_cmd], env={**env_base, "CHECKOUT": str(leaked_checkout)}, check=True)
    assert not (leaked_checkout / "day5" / "problem.go").exists()
    assert subprocess.check_output(["git", "cat-file", "-p", fixed_blob], cwd=leaked_checkout) == reference_bytes
    assert future_commit in git("rev-list", "--all", "--reflog", f"^{base}", cwd=leaked_checkout).splitlines()

    # 2. Repair the row and confirm both setup_commands and archived task.toml match.
    row = repair_release.repaired_row(_release_row(task))
    assert hashlib.sha256(row["task_spec"].encode()).hexdigest() == row["task_sha256"]
    repaired = json.loads(row["task_spec"])
    (command,) = repaired["environment_requirements"]["setup_commands"]
    manifest_res = next(r for r in repaired["resources"]["verifier"] if r["path"] == "task.toml")
    manifest = base64.b64decode(manifest_res["source"]["content_base64"]).decode()
    assert tomllib.loads(manifest)["environment"]["setup"]["command"] == command
    assert repaired["id"] == task["id"] and repaired["grader"] == task["grader"] and repaired["tags"] == task["tags"]

    repaired_checkout = tmp_path / "repaired"
    repaired_cmd = command.replace("/testbed", '"$CHECKOUT"')
    env = {**env_base, "CHECKOUT": str(repaired_checkout)}

    # A failed cleanup must stop setup before Git can reuse a previous checkout.
    git("clone", "-q", upstream.as_uri(), str(repaired_checkout))
    fake_rm = tmp_path / "rm"
    fake_rm.write_text("#!/bin/sh\nexit 1\n")
    fake_rm.chmod(0o755)
    failed = subprocess.run(["sh", "-c", repaired_cmd], env={**env, "PATH": f"{tmp_path}:{env['PATH']}"})
    assert failed.returncode != 0
    assert git("rev-parse", "HEAD", cwd=repaired_checkout) == future_commit

    # Run the repaired setup cleanly and verify all leak vectors are closed.
    subprocess.run(["sh", "-c", repaired_cmd], env=env, check=True)
    assert git("rev-parse", "HEAD", cwd=repaired_checkout) == base
    assert git("write-tree", cwd=repaired_checkout) == tree
    assert not (repaired_checkout / "day5" / "problem.go").exists()
    assert (repaired_checkout / "link").is_symlink()
    assert git("status", "--porcelain", cwd=repaired_checkout) == ""
    assert git("remote", cwd=repaired_checkout) == ""
    assert git("stash", "list", cwd=repaired_checkout) == ""
    assert git("tag", cwd=repaired_checkout) == "v1.0"
    assert git("describe", "--tags", cwd=repaired_checkout) == git("describe", "--tags", base)
    assert git("rev-list", "--all", "--reflog", f"^{base}", cwd=repaired_checkout) == ""
    assert future_commit not in git("log", "--all", "--format=%H", cwd=repaired_checkout).splitlines()
    for obj in (future_commit, future_tree, fixed_blob):
        assert subprocess.run(["git", "cat-file", "-e", obj], cwd=repaired_checkout).returncode != 0

    # Solver can still edit files and inspect its own diff.
    (repaired_checkout / "README.md").write_text("solver edit\n")
    assert git("diff", "--name-only", cwd=repaired_checkout) == "README.md"


def test_sealed_task_enforces_base_only_checkout_and_fails_closed():
    base = "c75c744ad55327777ab60d4eb2f44abeea91207a"
    legacy_wrapper = _archived_task(base)
    lowered = sealed.sealed_task(json.dumps(legacy_wrapper))
    cmds = lowered.environment_requirements.setup_commands
    assert cmds
    assert all("git clone" not in cmd for cmd in cmds)
    expected_fetch = f"git fetch --no-write-fetch-head --no-recurse-submodules {PROJECT_URL} {base}:refs/heads/base"
    assert any(expected_fetch in cmd for cmd in cmds)

    # Already-repaired wrappers lower idempotently with identical setup commands.
    repaired_row = repair_release.repaired_row(_release_row(legacy_wrapper))
    lowered_again = sealed.sealed_task(repaired_row["task_spec"])
    assert lowered_again.environment_requirements.setup_commands == lowered.environment_requirements.setup_commands

    # Unrecognized git clone commands fail closed rather than silently admitting a leaky checkout.
    unknown_clone = _archived_task(base, setup_command=shlex.join(["bash", "-c", f"git clone {PROJECT_URL} /testbed"]))
    with pytest.raises(ValueError, match="Unrecognized git clone"):
        sealed.sealed_task(json.dumps(unknown_clone))

    # A second git clone of the target repo elsewhere in a script also fails closed.
    extra_clone = _legacy_setup_command(base)
    args = shlex.split(extra_clone)
    args[2] += f"\ngit clone {PROJECT_URL} /tmp/extra"
    with pytest.raises(ValueError, match="still contains a git clone"):
        checkout.repaired_bash_setup(shlex.join(args))

    # A secondary git clone of an unrelated third-party test fixture (e.g. w3c/qt3tests) is preserved.
    dep_clone = _legacy_setup_command(base)
    args = shlex.split(dep_clone)
    args[2] += "\n( git clone https://github.com/w3c/qt3tests.git test/assets/qt3tests ) || true"
    repaired_with_dep = checkout.repaired_bash_setup(shlex.join(args))
    assert "w3c/qt3tests.git" in repaired_with_dep
    assert f"git fetch --no-write-fetch-head --no-recurse-submodules {PROJECT_URL} {base}:refs/heads/base" in repaired_with_dep
