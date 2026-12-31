# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The train metrics carry the RMS of what each layer's attention and MLP sublayers read and write."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import experiments.grug.fast_track.test_kda_local as t
from experiments.grug.fast_track.model import _ACTIVATION_STAT_TOKEN_STRIDE

_SITES = ("attn_in", "attn_out", "mlp_in", "mlp_out")


@pytest.mark.parametrize("dense_mlp", [False, True])
def test_every_layer_logs_sublayer_input_and_output_rms(dense_mlp: bool):
    mesh, model = t._model(dense_mlp=dense_mlp)
    tokens = jax.random.randint(jax.random.PRNGKey(1), (2, t._SEQ), 0, t._VOCAB)
    with jax.set_mesh(mesh):
        _, metrics = eqx.filter_jit(
            lambda m: m.next_token_loss(tokens, jnp.ones(tokens.shape), return_router_metrics=True)
        )(model)
    rms = {
        site: np.array([metrics[f"train/aux/outstat/{site}_rms_L{i}"] for i in range(model.config.num_layers)])
        for site in _SITES
    }
    for values in rms.values():
        assert np.all(np.isfinite(values)) and np.all(values > 0)
    # Layer 0's attention gate has one source, the normed token embedding, so that is the stream it reads.
    with jax.set_mesh(mesh):
        embedded = model.embed_gated_norm(model.embed_norm(model.token_embed[tokens]))
    sampled = np.asarray(embedded)[:, ::_ACTIVATION_STAT_TOKEN_STRIDE]
    np.testing.assert_allclose(rms["attn_in"][0], np.sqrt(np.mean(np.square(sampled))), rtol=1e-5)
