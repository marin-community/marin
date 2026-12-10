# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import json
import os
import shlex
import subprocess
import tomllib
from pathlib import Path

from experiments.post_training.task_curation.datasets.swe_rebench_v2.repair_release import repaired_row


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
    url = "https://github.com/example/project"
    original = (
        f"git clone -o origin {url} /testbed\nchmod -R 777 /testbed\ncd /testbed\n"
        f"git reset --hard {base}\ngit remote remove origin"
    )
    checkout = tmp_path / "checkout"
    setup = shlex.join(["bash", "-c", "set -eu\n" + original + "\nprintf '%s' \"done\""])
    manifest = "[environment.setup]\ncommand = " + json.dumps(setup) + "\n"
    resource = {"path": "task.toml", "source": {"content_base64": base64.b64encode(manifest.encode()).decode()}}
    task = {
        "id": "fixture",
        "environment_requirements": {"setup_commands": [setup]},
        "resources": {"verifier": [resource]},
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["harbor"],
    }
    encoded = json.dumps(task)
    row = repaired_row(
        {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
    )
    assert hashlib.sha256(row["task_spec"].encode()).hexdigest() == row["task_sha256"]
    repaired = json.loads(row["task_spec"])
    (command,) = repaired["environment_requirements"]["setup_commands"]
    (resource,) = repaired["resources"]["verifier"]
    manifest = base64.b64decode(resource["source"]["content_base64"]).decode()
    assert tomllib.loads(manifest)["environment"]["setup"]["command"] == command
    assert repaired["id"] == task["id"] and repaired["grader"] == task["grader"] and repaired["tags"] == task["tags"]
    command = command.replace("/testbed", str(checkout))
    env = {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": url,
    }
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
