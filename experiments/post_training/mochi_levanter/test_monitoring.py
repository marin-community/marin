# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np

from experiments.post_training.mochi_levanter.objective import projection_statistics, selected_logprobs


def test_monitored_projection_matches_dense_temperature_scaled_entropy_and_original_gradients():
    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.normal(size=(2, 9, 8)), dtype=jnp.float32)
    w = jnp.asarray(rng.normal(size=(8, 21)), dtype=jnp.float32)
    ids = jnp.asarray(rng.integers(0, 21, size=(2, 9, 3)))
    mask = jnp.asarray(rng.integers(0, 2, size=(2, 9)), dtype=jnp.float32)
    temperature = 0.7

    def monitored(hidden, weight):
        scores, entropy = projection_statistics(
            hidden, weight, ids, loss_mask=mask, temperature=temperature, report_entropy=True
        )
        return jnp.sum((scores.sum(-1) + entropy) * mask), (scores, entropy)

    def original(hidden, weight):
        scores = selected_logprobs(hidden, weight, ids, loss_mask=mask, temperature=temperature)
        return jnp.sum(scores.sum(-1) * mask)

    (_, (scores, entropy)), grads = jax.value_and_grad(monitored, (0, 1), has_aux=True)(x, w)
    logprobs = jax.nn.log_softmax(x @ w / temperature)
    expected = -(jnp.exp(logprobs) * logprobs).sum(-1)
    np.testing.assert_allclose(entropy, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(scores, jnp.take_along_axis(logprobs, ids, axis=-1), rtol=1e-6, atol=1e-6)
    jax.tree.map(np.testing.assert_array_equal, grads, jax.grad(original, (0, 1))(x, w))
