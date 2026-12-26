# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Native Llama core in a Levanter environment without marin-haliax."""

from importlib.util import find_spec

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType

from levanter.data.text.examples import GrugLmExample
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding


def main():
    assert find_spec("haliax") is None, "Run this check with marin-haliax omitted"
    mesh = jax.make_mesh((1, 2), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    layout = NativeLlamaSharding(batch_axes=("data",), fsdp_axis="data", model_axis="model")
    config = NativeLlamaConfig(
        vocab_size=128, hidden_dim=64, intermediate_dim=128, num_layers=2, num_heads=4, num_kv_heads=2
    )
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        model = config.build(key=jax.random.key(42), sharding=layout)
        tokens = jax.sharding.reshard(jnp.array([[3, 87, 3, 121], [2, 7, 90, 7]]), layout.tokens)
        batch = jax.vmap(GrugLmExample.causal)(tokens)

        @eqx.filter_jit
        @eqx.filter_value_and_grad
        def next_token_loss(model, batch):
            return model.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask)

        loss, grads = next_token_loss(model, batch)
        logits = eqx.filter_jit(model)(tokens, batch.attn_mask)
        log_probs = np.asarray(jax.nn.log_softmax(logits, axis=-1))
        targets = np.asarray(tokens)[:, 1:, None]
        expected = -np.take_along_axis(log_probs[:, :-1], targets, axis=-1).mean()
        np.testing.assert_allclose(loss, expected, rtol=1e-5, atol=1e-5)
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
        assert np.any(np.asarray(grads.get_lm_head()))


if __name__ == "__main__":
    main()
