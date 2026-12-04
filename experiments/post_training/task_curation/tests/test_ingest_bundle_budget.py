# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ingest worker and resurvey bundles stay well under iris's bundle cap."""

import ast
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest
from iris.cluster.bundle import MAX_BUNDLE_SIZE_BYTES
from iris.cluster.client.bundle import collect_workspace_files, create_workspace_zip

from experiments.post_training.task_curation.ingest_stages.environment import WORKER_PACKAGES
from experiments.post_training.task_curation.ingest_stages.guard import (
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
    for name in ("atlas-ingest-request.json", "atlas-ingest-landings.jsonl", "atlas-resurvey-request.json"):
        assert not exclude.search(name), f"the bundle exclude vetoes the submission include {name}"
    for root in BUNDLE_SOURCE_ROOTS:
        assert any(relative.startswith(root) for relative in relatives), f"bundle lacks {root}"
    # Everything outside the kept roots is gone: the bundle no longer tracks
    # total repository growth. Every root-level file rides with the machinery —
    # hatchling reads the root LICENSE and member READMEs, the pyrefly baseline
    # and the submission documents are root-level — so "no slash in the path"
    # carries the next root file without another landing.
    for carried in relatives:
        assert (
            carried.startswith(BUNDLE_SOURCE_ROOTS)
            or carried.startswith("vendor/harbor/src/")
            or "/" not in carried
            or carried.startswith("vendor/")
        ), f"bundle carries out-of-root file {carried}"


@pytest.mark.timeout(180)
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


def _experiment_import_closure(entry: Path) -> set[Path]:
    """Every in-repo ``experiments/**`` module the entry's import graph reaches.

    Static walk over Import/ImportFrom at every depth (function-level imports
    included), resolving absolute ``experiments.*`` and relative imports to
    files. A name that matches a file is treated as a module: the walk
    over-approximates, which only ever carries extra files.
    """
    experiments_root = _repo_root() / "experiments"
    seen: set[Path] = set()
    queue = [entry.resolve()]

    def resolve_module(base_parts: list[str], name: str | None) -> Path | None:
        parts = [*base_parts, *(name.split(".") if name else [])]
        if not parts or parts[0] != "experiments":
            return None
        module = experiments_root.joinpath(*parts[1:]).with_suffix(".py")
        if module.is_file():
            return module
        package = experiments_root.joinpath(*parts[1:], "__init__.py")
        if package.is_file():
            return package
        return None

    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        relative = module.relative_to(experiments_root).with_suffix("")
        package_parts = relative.parts[:-1]
        for node in ast.walk(ast.parse(module.read_text(), filename=str(module))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolved = resolve_module([], alias.name)
                    if resolved:
                        queue.append(resolved)
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            base_parts = package_parts[: len(package_parts) - (node.level - 1)] if node.level else []
            parent = resolve_module(list(base_parts), node.module)
            if parent:
                queue.append(parent)
            for alias in node.names:
                sub_base = [
                    *base_parts,
                    *(node.module.split(".") if node.module else []),
                ]
                submodule = resolve_module(sub_base, alias.name)
                if submodule:
                    queue.append(submodule)
    return seen


def test_bundle_carries_the_worker_import_closure():
    """The bundle carries every ``experiments/**`` module the workers import.

    The container's worker and resurvey entrypoints import the task_curation
    package closure from the bundle alone. The targeted exclude bit lane by
    lane tonight — the root LICENSE (hatchling), the root config/ (rigging's
    forced include), then experiments/post_training/glm.py (pipeline.py and a
    dozen task_curation modules reach it) and the experiments/datakit subtree
    the lexical stage's decontam config pulls — each dying the prepare or
    resurvey worker at import or build time in-region, and the uv-sync closure
    test cannot see python imports. The roots keep the whole experiments tree
    now; this walk pins that decision: if anyone re-slims the roots, the test
    names the reached modules the bundle would drop instead of failing on Iris.
    """
    workspace = _repo_root()
    exclude = re.compile(BUNDLE_EXCLUDE_PATTERN)
    files = collect_workspace_files(workspace, exclude=exclude, extra_includes=())
    carried = {path.relative_to(workspace).as_posix() for path in files}
    machinery = Path("experiments/post_training/task_curation/ingest_stages")
    for entry in ("worker.py", "resurvey.py"):
        closure = _experiment_import_closure(workspace / machinery / entry)
        missing = sorted(
            path.relative_to(workspace).as_posix()
            for path in closure
            if path.relative_to(workspace).as_posix() not in carried
        )
        assert not missing, f"the bundle drops {entry}'s import closure: {missing[:8]}"
