# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired-pin control launcher's submission contract."""

import pytest

import experiments.post_training.task_curation.launch_repaired_pin_controls as launcher
from experiments.post_training.task_curation.launch_repaired_pin_controls import (
    SECRET_REFERENCE_NAMES,
    submit_argv,
)


def test_submit_argv_carries_the_secret_references_by_name():
    """The job spec must reference every secret BY NAME, never a plaintext value.

    The Daytona verifier factory reads its org key from the task environment at
    construction, so a missing reference fails every row at setup (the smoke5
    failure); and a resolved plaintext key in the argv lands in the stored Iris
    job spec (the smoke6 follow-up). The values resolve from the secret stores
    into the submission environment at submit time; building the argv resolves
    nothing, and the stored spec carries only the env:<name> references.
    """
    monkeypatch = pytest.MonkeyPatch()

    def refuse(name: str, *args, **kwargs):
        raise AssertionError(f"submit_argv resolved a secret: {name}")

    monkeypatch.setattr(launcher, "require_secret", refuse)
    monkeypatch.setattr(launcher, "resolve_secret_spec", refuse)
    try:
        argv = submit_argv("atlas-rst-pin-controls-test-s0", "bash -c run-the-shard")
    finally:
        monkeypatch.undo()

    joined = " ".join(argv)
    for secret in SECRET_REFERENCE_NAMES:
        assert f"--secret {secret} env:{secret}" in joined, secret
    assert "dtn_" not in joined and "resolved" not in joined
    assert argv[argv.index("--job-name") + 1] == "atlas-rst-pin-controls-test-s0"
    assert argv[-1] == "bash -c run-the-shard"
