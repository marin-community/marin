# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The atlas-push pointer-deletion gate refuses silent admission-pointer losses.

Five qualification admissions were silently dropped when later landings' rebase takes
resolved against versions without them (ruling 2026-11-29). The gate now refuses a
landing whose net diff deletes a datasets/ingest_admissions pointer unless the commit
message declares the removal with ``RegistryPointer-Removal: <filename>``.
"""

import subprocess
from pathlib import Path

POINTER_DIR = "experiments/post_training/task_curation/datasets/ingest_admissions"
POINTER = POINTER_DIR + "/aaaaaaaaaaaa5de1b357c9311b83d48b7aa5e19fcbef1f6e8f18f4ff30eee7a44.json"


def gate_refuses(repo: Path, base: str, head: str) -> str:
    """Replicate the atlas-push gate's deletion decision against a base..head pair."""
    deleted = subprocess.run(
        ["git", "diff", "--diff-filter=D", "--name-only", f"{base}..{head}", "--", POINTER_DIR],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert deleted.strip(), "the probe pair must delete the pointer"
    for pointer in deleted.splitlines():
        name = Path(pointer).name
        messages = subprocess.run(
            ["git", "log", "--format=%B", f"{base}..{head}"], cwd=repo, capture_output=True, text=True
        ).stdout
        if f"RegistryPointer-Removal: {name}" not in messages:
            return "refused"
    return "accepted"


def _commit(repo: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=repo, check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()


def _init(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    (repo / POINTER_DIR).mkdir(parents=True)
    (repo / POINTER).write_text('{"repo": "r", "revision": "' + "a" * 40 + '", "path": "p", "sha256": "s"}\n')
    return _commit(repo, "seed the pointer")


def test_an_undeclared_pointer_deletion_is_refused(tmp_path):
    repo = tmp_path / "repo"
    base = _init(repo)
    (repo / POINTER).unlink()
    head = _commit(repo, "a landing that silently lost the pointer")
    assert gate_refuses(repo, base, head) == "refused"


def test_a_declared_pointer_deletion_is_accepted(tmp_path):
    repo = tmp_path / "repo"
    base = _init(repo)
    (repo / POINTER).unlink()
    removal = f"RegistryPointer-Removal: {Path(POINTER).name}"
    head = _commit(repo, f"a landing that removes a superseded admission\n\n{removal}")
    assert gate_refuses(repo, base, head) == "accepted"
