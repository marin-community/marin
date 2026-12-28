# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.testing.devices import use_test_devices

from experiments.post_training.mochi_levanter.objective import (
    HeadScores,
    PolicyConfig,
    policy_token_losses,
    selected_logprobs,
)


def test_tis_uses_global_token_count_and_detaches_old_policy():
    mask = jnp.array([[1.0, 0, 1], [1, 1, 1]])
    current = jnp.log(jnp.array([[0.6, jnp.nan, 0.1], [0.28, 0.2, 0.2]]))
    behavior = jnp.log(jnp.array([[0.2, jnp.nan, 0.2], [0.4, 0.2, 0.4]]))
    advantages = jnp.array([[2.0, jnp.nan, -1.0], [-1, 2, 1]])
    config = PolicyConfig(temperature=0.7)

    def loss(scores, old, correction):
        return (
            jnp.sum(
                policy_token_losses(
                    scores,
                    advantages=advantages,
                    loss_mask=mask,
                    rollout_logprobs=behavior,
                    old_logprobs=old,
                    correction_weights=correction,
                    config=config,
                )
            )
            / mask.sum()
        )

    expected = np.array([[-4, 0, 0.5], [0.7, -2, -0.5]]) / 5
    value, grad = jax.value_and_grad(loss)(current, None, None)
    np.testing.assert_allclose(value, expected.sum(), atol=1e-6)
    np.testing.assert_allclose(grad, expected, atol=1e-6)
    explicit = jnp.array([[2.0, jnp.nan, 0.5], [0.7, 1, 0.5]])
    # Change the first weight to exercise the supplied correction path independently.
    explicit = explicit.at[0, 0].set(0.3)
    grads = jax.grad(loss, argnums=(0, 1, 2))(current, current, explicit)
    expected[0, 0] = -0.6 / 5
    np.testing.assert_allclose(grads[0], expected, atol=1e-6)
    np.testing.assert_array_equal(grads[1], 0)
    np.testing.assert_array_equal(grads[2], 0)


@pytest.mark.parametrize("advantage", [-1.5, 0.75])
def test_centering_cancels_expected_gradient_with_exact_tail(advantage):
    # Enumerate all sampled actions. With one omitted token, reconstructed tail mass
    # is exact, even with active TIS truncation and directional PPO clipping.
    logits = jnp.log(jnp.array([0.5, 0.18, 0.16, 0.16]))
    old = jnp.log(jnp.array([0.35, 0.2, 0.3, 0.15]))
    behavior = jnp.log(jnp.array([0.1, 0.45, 0.4, 0.05]))

    def expected_loss(x, centered):
        lp = jax.nn.log_softmax(x)

        def sampled(i):
            head = HeadScores(lp[None, None, :3], behavior[None, None, :3], old[None, None, :3])
            return jnp.sum(
                policy_token_losses(
                    lp[i, None, None],
                    advantages=jnp.full((1, 1), advantage),
                    loss_mask=jnp.ones((1, 1)),
                    rollout_logprobs=behavior[i, None, None],
                    old_logprobs=old[i, None, None],
                    correction_weights=None,
                    config=PolicyConfig(temperature=1),
                    head=head if centered else None,
                )
            )

        return jnp.dot(jnp.exp(behavior), jax.vmap(sampled)(jnp.arange(4)))

    assert jnp.linalg.norm(jax.grad(expected_loss)(logits, False)) > 0.01
    np.testing.assert_allclose(jax.grad(expected_loss)(logits, True), 0, atol=1e-6)


def test_masked_candidate_sentinels_leave_loss_and_gradients_unchanged():
    # The middle position belongs to a tool response. Only the surrounding
    # actions have top-k candidates under the rollout and learner policies.
    mask = jnp.array([[1.0, 0, 1]])
    sampled = jnp.log(jnp.array([[0.25, 0.1, 0.4]]))
    candidates = jnp.log(jnp.array([[[0.25, 0.3], [0.1, 0.1], [0.4, 0.2]]]))

    def loss(head):
        return jnp.sum(
            policy_token_losses(
                sampled,
                advantages=jnp.array([[1.0, 0, -1.0]]),
                loss_mask=mask,
                rollout_logprobs=sampled - 1,
                old_logprobs=sampled,
                correction_weights=None,
                config=PolicyConfig(temperature=1),
                head=HeadScores(head, head - 1, head),
            )
        )

    clean, grad = jax.value_and_grad(loss)(candidates)
    poisoned, poisoned_grad = jax.value_and_grad(loss)(candidates.at[:, 1].set(jnp.nan))
    np.testing.assert_array_equal(poisoned, clean)
    np.testing.assert_array_equal(poisoned_grad, grad)
    np.testing.assert_array_equal(poisoned_grad[:, 1], 0)
    assert jnp.linalg.norm(grad) > 0.01


@pytest.mark.parametrize(
    "advantage,current,old,expected",
    [
        # Only the candidate can contribute. The tail clips out for this advantage sign.
        (-1.0, -1.0, -20.99, -np.exp(-1.0)),
        (-1.0, -1.0, -21.0, -np.exp(-1.0)),
        (-1.0, -1.0, -21.01, 0.0),
        (-1.0, np.log(0.5), -30.0, 0.0),
        (1.0, -20.99, -1.0, np.exp(-20.99)),
        (1.0, -21.0, -1.0, np.exp(-21.0)),
        (1.0, -21.01, -1.0, 0.0),
        # The candidate saturates but the tail stays active at a ratio of 0.9.
        (-1.0, np.log(0.1), -30.0, 0.1),
        # Both actions are active with identical old and current policies, even at tiny old/behavior.
        (1.0, -30.0, -30.0, 0.0),
    ],
)
def test_centering_gradient_at_log_ratio_bound(advantage, current, old, expected):
    # With two equally likely behavior actions, TIS never truncates. An active
    # candidate contributes A * p to the correction and an active tail subtracts A * p.
    behavior = jnp.log(jnp.array([[0.5]]))
    scores = jnp.array([[current]])
    old = jnp.array([[old]])

    def loss(candidate):
        return jnp.sum(
            policy_token_losses(
                scores,
                advantages=jnp.full_like(scores, advantage),
                loss_mask=jnp.ones_like(scores),
                rollout_logprobs=behavior,
                old_logprobs=old,
                correction_weights=None,
                config=PolicyConfig(temperature=1),
                head=HeadScores(candidate[..., None], behavior[..., None], old[..., None]),
            )
        )

    np.testing.assert_allclose(jax.grad(loss)(scores), [[expected]], atol=1e-17, rtol=3e-6)


def test_uneven_partitions_keep_global_normalization_and_directional_clipping():
    # Both partitions include actions clipped in opposite directions by PPO.
    # The last action has an uncapped TIS weight of four and a ratio of 1.1.
    scores = jnp.log(jnp.array([0.3, 0.3, 0.1, 0.1, 0.22]))
    old = jnp.log(jnp.full_like(scores, 0.2))
    behavior = jnp.log(jnp.array([0.2, 0.2, 0.2, 0.2, 0.05]))
    advantages = jnp.array([1.0, -1.0, -1.0, 1.0, 1.0])

    def loss(current):
        numerator = sum(
            jnp.sum(
                policy_token_losses(
                    current[part],
                    advantages=advantages[part],
                    loss_mask=jnp.ones_like(current[part]),
                    rollout_logprobs=behavior[part],
                    old_logprobs=old[part],
                    correction_weights=None,
                    config=PolicyConfig(temperature=1.0),
                )
            )
            for part in (slice(2), slice(2, None))
        )
        return numerator / scores.size

    value, grad = jax.value_and_grad(loss)(scores)
    np.testing.assert_allclose(value, (-1.2 + 1.5 + 0.8 - 0.5 - 2.2) / 5, atol=1e-6)
    np.testing.assert_allclose(grad, np.array([0, 1.5, 0, -0.5, -2.2]) / 5, atol=1e-6)


def test_bf16_projection_preserves_small_blocks_at_262k_context():
    # One CP4 shard. Reverse-mode visits the strong final block first, then 63
    # blocks whose individual gradients fall below one BF16 ulp of that block.
    rows = 262_144 // 4
    hidden = jnp.ones((1, rows, 2), jnp.bfloat16)
    ids = jnp.zeros((1, rows, 1), jnp.int32)
    weights = jnp.full(ids.shape, 1 / 1024).at[:, -1024:].set(1)

    def score(projection):
        return jnp.sum(selected_logprobs(hidden, projection, ids, loss_mask=weights[..., 0], temperature=1.0) * weights)

    gradient = jax.grad(score)(jnp.zeros((2, 2), jnp.bfloat16))
    # At zero logits each class has probability 1/2.
    total = (1024 + (rows - 1024) / 1024) / 2
    expected = jnp.asarray([[total, -total]] * 2, jnp.bfloat16)
    np.testing.assert_array_equal(gradient, expected)


@pytest.mark.multidevice
def test_context_sharded_candidate_scores_and_gradients():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(2, 2050, 4)).astype(np.float32)
    w = rng.normal(size=(4, 11)).astype(np.float32)
    ids = rng.integers(0, 11, size=(2, 2050, 3), dtype=np.int32)
    # One empty rank, one empty block on an active rank, and a partial block.
    mask = np.ones(x.shape[:2], np.float32)
    mask[0, :1025] = 0
    mask[1, :1024] = 0
    mask[1, 1400:1600] = 0
    weights = rng.normal(size=ids.shape).astype(np.float32) * mask[..., None]

    def reference(x, w):
        lp = jax.nn.log_softmax((x @ w) / 0.7, axis=-1)
        return (jnp.take_along_axis(lp, ids, axis=-1) * weights).mean()

    expected = jax.value_and_grad(reference, argnums=(0, 1))(jnp.asarray(x), jnp.asarray(w))
    with use_test_devices(4) as devices:
        mesh = Mesh(np.array(devices).reshape(2, 2), ("expert", "context"), axis_types=(AxisType.Explicit,) * 2)
        shard = NamedSharding(mesh, P("expert", "context", None))
        with jax.set_mesh(mesh):

            def projected(a, b, targets, coeff, valid):
                return (selected_logprobs(a, b, targets, loss_mask=valid, temperature=0.7) * coeff).mean()

            actual = jax.jit(jax.value_and_grad(projected, argnums=(0, 1)))(
                jax.device_put(x, shard),
                jax.device_put(w, NamedSharding(mesh, P("expert", None))),
                jax.device_put(ids, shard),
                jax.device_put(weights, shard),
                jax.device_put(mask, NamedSharding(mesh, P("expert", "context"))),
            )
            for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                np.testing.assert_allclose(got, want, atol=1e-6, rtol=1e-5)


def test_bf16_projection_resolves_logits_within_one_bf16_step():
    # Both logits round to 12 in BF16. Their difference changes the policy ratio.
    hidden = jnp.array([[[1, 1 / 32]]], jnp.bfloat16)
    projection = jnp.array([[12, 12], [1, 0]], jnp.bfloat16)
    ids = jnp.array([[[0, 1]]])
    # CPU fusion can elide the intermediate BF16 rounding under jit.
    with jax.disable_jit():
        scores = selected_logprobs(hidden, projection, ids, loss_mask=jnp.ones((1, 1)), temperature=1.0)
    expected = jax.nn.log_softmax(jnp.array([[[1 / 32, 0]]]))
    np.testing.assert_allclose(scores, expected, atol=1e-6)


@pytest.mark.multidevice
def test_bf16_head_gradient_rounds_after_shards_cancel():
    # Two blocks per shard. The first shard contributes 512 + 1, the last
    # contributes -512. Rounding each shard to BF16 loses the residual.
    with use_test_devices(4) as devices:
        mesh = Mesh(np.array(devices).reshape(2, 2), ("expert", "context"), axis_types=(AxisType.Explicit,) * 2)
        with jax.set_mesh(mesh):
            coeff = np.zeros((2, 4096), np.float32)
            coeff[0, :1024] = 1
            coeff[0, 1024:2048] = 1 / 512
            coeff[1, -1024:] = -1
            weights = jax.device_put(coeff, NamedSharding(mesh, P("expert", "context")))
            projection = jax.device_put(jnp.zeros((2, 2), jnp.bfloat16), NamedSharding(mesh, P("expert", None)))

            def score(head, scale):
                hidden = jnp.broadcast_to(jnp.ones_like(scale, dtype=jnp.bfloat16)[..., None], (*scale.shape, 2))
                ids = jnp.zeros_like(scale, dtype=jnp.int32)[..., None]
                scores = selected_logprobs(hidden, head, ids, loss_mask=jnp.abs(scale), temperature=1.0)
                return jnp.sum(scores[..., 0] * scale)

            gradient = jax.jit(jax.grad(score))(projection, weights)
            np.testing.assert_array_equal(gradient, jnp.array([[1, -1]] * 2, jnp.bfloat16))
