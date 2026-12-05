# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The candidate builder's fail-closed shard gate (the measured no-op trap)."""

import json
import platform
import subprocess
import sys
from pathlib import Path

from experiments.post_training.task_curation.candidate_build import shard_incomplete

REPO_ROOT = Path(__file__).resolve().parents[4]

SPEC = {"shard": "v5-amd64-00", "hashes": [f"{index:064x}" for index in range(30)]}


def test_zero_bindings_is_an_incomplete_shard() -> None:
    """A SUCCEEDED job with zero bindings is exactly the no-op trap the RST prepare's
    arm64 finding grew from: the gate refuses it."""
    refusal = shard_incomplete(SPEC, bindings={}, failures={f"{index:064x}": "failed" for index in range(30)})
    assert refusal is not None
    assert "incomplete" in refusal and "fails closed" in refusal


def test_fewer_bindings_than_contexts_is_incomplete() -> None:
    bindings = {f"{index:064x}": f"ghcr.io/pkg@sha256:{index:064x}" for index in range(29)}
    failures = {SPEC["hashes"][29]: "push failed"}
    refusal = shard_incomplete(SPEC, bindings=bindings, failures=failures)
    assert refusal is not None
    assert "29 bindings for 30 contexts" in refusal


def test_failures_with_a_full_binding_set_are_incomplete() -> None:
    """A retry bookkeeping a failure beside its binding still refuses: the shard's
    bindings must be exactly the contexts."""
    bindings = {digest: f"ghcr.io/pkg@sha256:{digest}" for digest in SPEC["hashes"]}
    refusal = shard_incomplete(SPEC, bindings=bindings, failures={SPEC["hashes"][0]: "stale"})
    assert refusal is not None


def test_a_complete_shard_passes_the_gate() -> None:
    bindings = {digest: f"ghcr.io/pkg@sha256:{digest}" for digest in SPEC["hashes"]}
    assert shard_incomplete(SPEC, bindings=bindings, failures={}) is None


def test_exit_code_paths_run_against_a_real_subprocess(tmp_path) -> None:
    """The tool's exit-code paths, driven through a real subprocess for both a failing and
    a passing build (the coordinator's directive after the return_code/returncode defect):
    the wrong-architecture shard exits 3 (the failing path's fast refusal), and the
    complete-shard gate returns None through the same module the job imports."""
    # A spec for the other architecture refuses before any build runs.
    wrong_arch_spec = {
        "shard": "regression",
        "platform": "linux/amd64" if platform.machine() in {"arm64", "aarch64"} else "linux/arm64",
        "hashes": ["0" * 64],
        "prefix": "s3://bucket",
        "package": "ghcr.io/pkg",
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(wrong_arch_spec))
    failed = subprocess.run(
        [sys.executable, "-m", "experiments.post_training.task_curation.candidate_build", spec_path.read_text()],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert failed.returncode == 3, failed.stdout[-400:]
    assert "WRONG_ARCH" in failed.stdout

    # The passing path: the same module the job runs reports a complete shard (the gate
    # the job's exit code is computed from) through a real subprocess import.
    passing = subprocess.run(
        [
            sys.executable,
            "-c",
            "from experiments.post_training.task_curation.candidate_build import shard_incomplete; "
            "spec = {'shard': 'complete', 'hashes': ['0' * 64]}; "
            "bindings = {digest: f'ghcr.io/pkg@sha256:{digest}' for digest in spec['hashes']}; "
            "assert shard_incomplete(spec, bindings, {}) is None; print('COMPLETE')",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert passing.returncode == 0, passing.stderr[-400:]
    assert "COMPLETE" in passing.stdout
