# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The candidate builder's fail-closed shard gate (the measured no-op trap)."""


from experiments.post_training.task_curation.candidate_build import shard_incomplete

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
