# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ingest worker and resurvey bundles stay well under iris's bundle cap."""

import os
import re
import subprocess
import tempfile
from pathlib import Path

from iris.cluster.bundle import MAX_BUNDLE_SIZE_BYTES
from iris.cluster.client.bundle import collect_workspace_files, create_workspace_zip

from experiments.post_training.task_curation.ingest_stages.environment import WORKER_PACKAGES
from experiments.post_training.task_curation.ingest_stages.submission import (
    BUNDLE_EXCLUDE_PATTERN,
    BUNDLE_SOURCE_ROOTS,
)

# Headroom under the cap: the bundle may flex with the machinery's own growth,
# but it must never again approach the 25MB limit the repo-wide sweep hit.
BUDGET = 20 * 1024 * 1024


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def test_bundle_stays_well_under_the_cap():
    """The submission-shaped bundle sits far below iris's 25MB maximum.

    The worker and resurvey submissions exclude everything outside the
    machinery's source roots (BUNDLE_SOURCE_ROOTS) and the root lock/config the
    container's scoped uv-sync reads. The full-workspace sweep this replaced
    measured 25.0MB against the cap on 2026-11-29 and grew with every lane's
    landing; this test fails if the targeted set ever regrows toward it.
    """
    workspace = _repo_root()
    exclude = re.compile(BUNDLE_EXCLUDE_PATTERN)
    blob = create_workspace_zip(
        workspace, exclude=exclude, extra_includes=("atlas-ingest-request.json", "atlas-ingest-landings.jsonl")
    )
    assert len(blob) < BUDGET, (
        f"ingest bundle {len(blob) / 1048576:.1f}MB exceeds the {BUDGET / 1048576:.0f}MB budget "
        f"(cap {MAX_BUNDLE_SIZE_BYTES / 1048576:.0f}MB); slim the bundle includes further"
    )


def test_bundle_carries_the_machinery_and_the_sync_closure():
    """The collected set has the ingest machinery, its lib closure and the root lock."""
    workspace = _repo_root()
    exclude = re.compile(BUNDLE_EXCLUDE_PATTERN)
    files = collect_workspace_files(
        workspace,
        exclude=exclude,
        extra_includes=("atlas-ingest-request.json", "atlas-ingest-landings.jsonl"),
    )
    relatives = {path.relative_to(workspace).as_posix() for path in files}
    for required in (
        "experiments/post_training/task_curation/ingest_stages/submission.py",
        "experiments/post_training/task_curation/ingest_stages/resurvey.py",
        "pyproject.toml",
        "uv.lock",
    ):
        assert required in relatives, f"bundle lacks {required}"
    # The exclude must not veto the submission's own includes: iris's
    # explicit_exclude carries the caller's exclude regex, so a root-level
    # request document matching nothing in the kept roots would vanish from the
    # bundle and the worker would die at startup reading its request. The
    # documents are written into the bundle worktree at submission time, so the
    # guard is the pattern, not the checkout tree.
    for name in ("atlas-ingest-request.json", "atlas-ingest-landings.jsonl"):
        assert not exclude.search(name), f"the bundle exclude vetoes the submission include {name}"
    for root in BUNDLE_SOURCE_ROOTS:
        assert any(relative.startswith(root) for relative in relatives), f"bundle lacks {root}"
    # Everything outside the kept roots is gone: the bundle no longer tracks
    # total repository growth.
    for carried in relatives:
        assert (
            carried.startswith(BUNDLE_SOURCE_ROOTS)
            or carried
            in {
                "pyproject.toml",
                "uv.lock",
                "LICENSE",
                ".python-version",
            }
            or carried.startswith("vendor/")
        ), f"bundle carries out-of-root file {carried}"


def test_bundle_uv_sync_closure_succeeds():
    """The trimmed bundle builds: the container's scoped uv-sync succeeds in it.

    The bundle is the container's only source tree — its setup script runs
    ``uv sync --frozen --package <worker packages>`` inside the extracted
    workspace, and every workspace member's build (hatchling reads
    README.md/LICENSE relative to each pyproject) must find its files. The
    junit and Magicoder prepares died at exactly this step when the targeted
    exclude dropped the root LICENSE. This test hardlinks the collected set
    into a scratch tree and runs the container's sync against it, so any
    build-required file the exclude drops fails here instead of on Iris.
    """
    workspace = _repo_root()
    exclude = re.compile(BUNDLE_EXCLUDE_PATTERN)
    files = collect_workspace_files(
        workspace,
        exclude=exclude,
        extra_includes=("atlas-ingest-request.json", "atlas-ingest-landings.jsonl"),
    )
    with tempfile.TemporaryDirectory(prefix="atlas-bundle-closure-") as temp:
        trimmed = Path(temp) / "workspace"
        for path in files:
            target = trimmed / path.relative_to(workspace)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target)
        subprocess.run(
            [
                "uv",
                "sync",
                "--frozen",
                "--no-dev",
                *[flag for package in WORKER_PACKAGES for flag in ("--package", package)],
                "--extra",
                "cpu",
                "--extra",
                "dedup",
            ],
            cwd=trimmed,
            check=True,
        )
