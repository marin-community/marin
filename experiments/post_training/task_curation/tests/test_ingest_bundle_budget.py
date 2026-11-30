# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ingest worker and resurvey bundles stay well under iris's bundle cap."""

import re
from pathlib import Path

from iris.cluster.bundle import MAX_BUNDLE_SIZE_BYTES
from iris.cluster.client.bundle import collect_workspace_files, create_workspace_zip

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
    for root in BUNDLE_SOURCE_ROOTS:
        assert any(relative.startswith(root) for relative in relatives), f"bundle lacks {root}"
    # Everything outside the kept roots is gone: the bundle no longer tracks
    # total repository growth.
    for carried in relatives:
        assert (
            carried.startswith(BUNDLE_SOURCE_ROOTS)
            or carried
            in {"pyproject.toml", "uv.lock", "LICENSE", "atlas-ingest-request.json", "atlas-ingest-landings.jsonl"}
            or carried.startswith("vendor/")
        ), f"bundle carries out-of-root file {carried}"
