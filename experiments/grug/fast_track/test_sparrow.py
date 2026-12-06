# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node sparrow: the Sparrow direction (arXiv 2611.31513, Algorithm 1) in ``_grug_scale_with_muon``.
No training: the Muon transform alone on leaves named and shaped like the S7 recipe's, on CPU with no mesh."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon, sparrow_mode


def _tree():
    rng = np.random.default_rng(0)
    g = lambda *s: jnp.asarray(rng.standard_normal(s) * rng.uniform(0.2, 5.0, size=s[:-1] + (1,)), jnp.float32)
    return {
        "stacked_blocks": {"stacked": {
            "mlp": {"expert_mlp": {"w_up": g(2, 3, 16, 24), "w_down": g(2, 3, 24, 16)}},  # [L, E, in, out], tall up
            "shared": [{"w_up": g(2, 32, 24), "w_down": g(2, 24, 32)}],  # wide shared up: no row bound
            "attn": {"w_o": g(2, 32, 32)},
        }},
        "kda_blocks": {"stacked": {"attn": {"w_g": g(2, 32, 48), "w_q": g(2, 32, 32)}}},
    }


def _step(sparrow, grads):
    opt = _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, sparrow=sparrow)
    state = opt.init(grads)
    out, _ = opt.update(grads, state, grads)
    return out


def _cols(x):
    return np.asarray(jnp.sqrt(jnp.sum(jnp.square(x), axis=-2)))


def test_modes_follow_names_and_shapes():
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_up", (2, 3, 16, 24)) == "rowspec"
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_up", (2, 3, 24, 16)) == "spectral"  # wide: redundant
    assert sparrow_mode("kda_blocks.stacked.shared.0.w_up", (2, 16, 24)) == "rowspec"
    assert sparrow_mode("kda_blocks.stacked.attn.w_g", (2, 32, 48)) == "row"
    assert sparrow_mode("stacked_blocks.stacked.attn.w_o", (2, 32, 32)) == "spectral"
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_down", (2, 3, 24, 16)) == "spectral"


def test_off_is_muon_and_spectral_leaves_are_unchanged():
    grads = _tree()
    muon, sp = _step(False, grads), _step(True, grads)
    t = lambda d: d["stacked_blocks"]["stacked"]
    for a, b in [(t(muon)["attn"]["w_o"], t(sp)["attn"]["w_o"]), (t(muon)["mlp"]["expert_mlp"]["w_down"], t(sp)["mlp"]["expert_mlp"]["w_down"]),
                 (t(muon)["shared"][0]["w_up"], t(sp)["shared"][0]["w_up"]),
                 (muon["kda_blocks"]["stacked"]["attn"]["w_q"], sp["kda_blocks"]["stacked"]["attn"]["w_q"])]:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_rowspec_is_rowclip_of_muon_of_row_normalized_momentum():
    grads = _tree()
    sp = _step(True, grads)["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    g = grads["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    row = g / jnp.sqrt(jnp.sum(jnp.square(g), axis=-2, keepdims=True))
    ref = _step(False, {"x": row})["x"]  # Muon on Row(G), with Muon's sqrt(fan_out / fan_in) scale
    ref = ref / jnp.maximum(1.0, jnp.sqrt(jnp.sum(jnp.square(ref), axis=-2, keepdims=True)))
    assert np.allclose(np.asarray(sp), np.asarray(ref), atol=1e-4)
    cols = _cols(sp)
    assert cols.max() <= 1.0 + 1e-4  # every output unit inside the row ball (r/s = sqrt(16/24) of the polar factor)
    assert (cols > 0.999).mean() > 0.2 and (cols < 0.98).any()  # the bound binds on some columns, not all


def test_row_leaf_is_unit_output_columns_of_the_momentum():
    grads = _tree()
    sp = _step(True, grads)["kda_blocks"]["stacked"]["attn"]["w_g"]
    g = grads["kda_blocks"]["stacked"]["attn"]["w_g"]
    assert np.allclose(_cols(sp), 1.0, atol=1e-5)
    cos = jnp.sum(sp * g, axis=-2) / (jnp.sqrt(jnp.sum(g * g, axis=-2)) * jnp.sqrt(jnp.sum(sp * sp, axis=-2)))
    assert np.allclose(np.asarray(cos), 1.0, atol=1e-5)


def test_sparrow_refuses_pre_norm():
    with pytest.raises(ValueError, match="pre_norm"):
        _grug_scale_with_muon(pre_norm="out", sparrow=True)


def test_sparrow_jits():
    grads = _tree()
    opt = _grug_scale_with_muon(sparrow=True)
    out, _ = jax.jit(opt.update)(grads, opt.init(grads), grads)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out))


def test_config_excludes_sparrow_with_other_directions_and_reads_env(monkeypatch):
    """opt-lead integration (Sparrow on the ladder-pin line): Sparrow is a Muon-direction variant, so the config
    refuses it beside OKLS / KL-Shampoo and beside muon_pre_norm."""
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    assert _optimizer(muon_sparrow=True).muon_sparrow
    for direction in ("okls", "kl_shampoo"):
        with pytest.raises(ValueError, match="muon_sparrow"):
            _optimizer(muon_sparrow=True, matrix_direction=direction)
    with pytest.raises(ValueError, match="muon_sparrow"):
        _optimizer(muon_sparrow=True, muon_pre_norm="out")
