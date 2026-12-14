# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import json
import os
import shlex
import subprocess
import tomllib
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from experiments.post_training.task_curation.datasets.swe_rebench_v2 import grader_warmup, repair_release

PROJECT_URL = "https://github.com/example/project"


def archived_task(base: str) -> dict:
    original = (
        "cd / && rm -rf /testbed && mkdir -p /testbed\n"
        f"git clone -o origin {PROJECT_URL} /testbed\nchmod -R 777 /testbed\ncd /testbed\n"
        f"git reset --hard {base}\ngit remote remove origin"
    )
    setup = shlex.join(["bash", "-c", "set -eu\n" + original + '\ncontrol_python=""\nprintf \'%s\' "done"'])
    manifest = "[environment.setup]\ncommand = " + json.dumps(setup) + "\n"
    resource = {
        "path": "task.toml",
        "source": {"kind": "inline_file", "content_base64": base64.b64encode(manifest.encode()).decode()},
    }
    native_test = "#!/bin/bash\nIFS= read -r -d '' HARBOR_TEST_CMD <<'HARBOR_TEST_CMD_EOF'\ntrue\nHARBOR_TEST_CMD_EOF\n"
    source_input = {"contract": {"grader_uid": 10002}, "tests": {"test.sh": native_test.encode().hex()}}
    bootstrap_input = {
        "path": grader_warmup.SOURCE_INPUT,
        "source": {
            "kind": "inline_file",
            "content_base64": base64.b64encode(zlib.compress(json.dumps(source_input).encode())).decode(),
        },
    }
    return {
        "id": "fixture",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix the project."}]},
        "source": {"dataset": "fixture", "revision": "1", "row": "0", "importer_revision": "1"},
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {"setup_commands": [setup]},
        "resources": {"verifier": [resource, bootstrap_input]},
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["harbor"],
    }


def release_row(task: dict) -> dict:
    encoded = json.dumps(task)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def test_invalid_task_prevents_release_publication(tmp_path, monkeypatch):
    task = archived_task("a" * 40)
    source = tmp_path / "source.parquet"
    destination = tmp_path / "release.parquet"
    rows = [release_row(task), release_row({**task, "answer_type": "unknown"})]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(repair_release, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())

    with pytest.raises(ValidationError, match="answer_type"):
        repair_release.repair_release(source, destination)

    assert not destination.exists()


def test_solver_checkout_contains_base_tree_and_no_later_objects(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()

    def git(*args: str, cwd: Path = upstream) -> str:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.org")
    git("commit", "--allow-empty", "-qm", "release")
    git("tag", "-a", "v1.0", "-m", "release v1.0")
    (upstream / "source").write_text("base\n")
    (upstream / "link").symlink_to("source")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    (upstream / "source").write_text("fixed\n")
    git("commit", "-qam", "reference fix")
    future = git("rev-parse", "HEAD")
    fixed_blob = git("rev-parse", "HEAD:source")
    git("tag", "later")
    checkout = tmp_path / "checkout"
    task = archived_task(base)
    row = repair_release.repaired_row(release_row(task))
    assert hashlib.sha256(row["task_spec"].encode()).hexdigest() == row["task_sha256"]
    repaired = json.loads(row["task_spec"])
    (command,) = repaired["environment_requirements"]["setup_commands"]
    (resource,) = (r for r in repaired["resources"]["verifier"] if r["path"] == "task.toml")
    manifest = base64.b64decode(resource["source"]["content_base64"]).decode()
    assert tomllib.loads(manifest)["environment"]["setup"]["command"] == command
    assert repaired["id"] == task["id"] and repaired["grader"] == task["grader"] and repaired["tags"] == task["tags"]
    command = command.replace("/testbed", '"$CHECKOUT"')
    env = {
        **os.environ,
        "CHECKOUT": str(checkout),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": PROJECT_URL,
    }
    # A failed cleanup must stop setup before Git can reuse the previous checkout.
    git("clone", "-q", upstream.as_uri(), str(checkout))
    rm = tmp_path / "rm"
    rm.write_text("#!/bin/sh\nexit 1\n")
    rm.chmod(0o755)
    failed = subprocess.run(["sh", "-c", command], env={**env, "PATH": f"{tmp_path}:{env['PATH']}"})
    assert failed.returncode != 0
    assert git("rev-parse", "HEAD", cwd=checkout) == future

    subprocess.run(["sh", "-c", command], env=env, check=True)
    assert git("rev-parse", "HEAD", cwd=checkout) == base
    assert git("write-tree", cwd=checkout) == tree
    assert (checkout / "link").is_symlink()
    assert git("status", "--porcelain", cwd=checkout) == ""
    assert git("remote", cwd=checkout) == ""
    assert git("tag", cwd=checkout) == "v1.0"
    assert git("describe", "--tags", cwd=checkout) == git("describe", "--tags", base)
    for obj in (future, fixed_blob):
        assert subprocess.run(["git", "cat-file", "-e", obj], cwd=checkout).returncode != 0
    (checkout / "source").write_text("solver edit\n")
    assert git("diff", "--name-only", cwd=checkout) == "source"


def test_grader_warmup_runs_the_test_command_as_the_grader_in_a_workspace_copy(tmp_path, monkeypatch):
    workspace = tmp_path / "testbed"
    workspace.mkdir()
    (workspace / "source").write_text("base\n")
    report = tmp_path / "report"
    test_command = f"""printf '%s|%s|%s' "$HOME" "$(cat source)" 'quoted "$x"' > {report} && touch created"""
    monkeypatch.setattr(grader_warmup, "TESTBED", str(workspace))
    # setpriv needs root; the stub drops its options and runs the command as the current user.
    stub = 'setpriv() { while [ "${1#--}" != "$1" ]; do shift; done; "$@"; }\nexport -f setpriv\n'
    script = stub + grader_warmup.warmup_script(grader_warmup.GraderTest(test_command, 10002))

    subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], check=True, capture_output=True)

    assert report.read_text() == f'{grader_warmup.GRADER_HOME}|base|quoted "$x"'
    assert sorted(p.name for p in workspace.iterdir()) == ["source"]
