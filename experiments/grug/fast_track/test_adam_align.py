# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node aam: ``adam_align=muonc`` (the Adam side of Belay's X0281 on the MuonH recipe).

Over a short schedule with fixed parameters and gradients on a tiny MoE: (1) only token_embed and the router weights
change group (to ``adamc_adam``); (2) every Muon matrix and the AdamH head take the recipe's update bitwise; (3) every
Adam-group leaf of rank >= 2 takes plain Adam's update minus ``lr_t MUONC_ADAMW_DECAY p`` and the rank-1 leaves plain
Adam's; (4) the ``adamc_adam`` leaves take plain Adam's update minus ``(lr_t^2 / lr_peak) MUONC_ADAMC_DECAY p``.
Plain Adam is the recipe with its gate/router decay off. No forward or backward pass: the optimizer alone, on two CPU
devices, as test_embed_lr_mult."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.test_radial_muonh import (  # noqa: F401 (fixture)
    _config,
    _optimizer,
)

_ADAM_LABELS = ("adam", "attn_res_query", "kda_beta_adam", "kda_decay", "null_gain", "router")


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def test_validation():
    with pytest.raises(ValueError):
        _optimizer(adam_align="adamw")
    with pytest.raises(ValueError):
        _optimizer(adam_align="muonc", embed_optimizer="ademamix", embed_lr_mult=4.0)
    with pytest.raises(ValueError):
        _optimizer(adam_align="muonc", adam_lr_mult=2.0)
    assert _optimizer().adam_align == ""
    assert _optimizer(adam_align="muonc").adam_align == "muonc"
    assert _optimizer(adam_align="muonc", embed_lr_mult=4.0).embed_lr_mult == 4.0  # node aae


def test_env_helper():
    from experiments.belay_loop.speedrun_arm import adam_align_extras

    assert adam_align_extras(("a=1",), {}) == (("a=1",), "")
    assert adam_align_extras(("a=1",), {"ADAM_ALIGN": "muonc"}) == (("a=1", "adam_align=muonc"), "-aamuonc")
    with pytest.raises(ValueError):
        adam_align_extras((), {"ADAM_ALIGN": "x0281"})
    from experiments.belay_loop.speedrun_arm import embed_lr_mult_extras

    assert embed_lr_mult_extras(("a=1",), 4.0, adam_align=True) == (("a=1", "embed_lr_mult=4.0"), "-el4")


def check_adam_align() -> None:
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import (
        ADAMC_ADAM_GROUP,
        ADAMC_EMBED_GROUP,
        MUONC_ADAMC_DECAY,
        MUONC_ADAMW_DECAY,
    )

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=False), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    total = 12
    sched = dict(warmup=2, muonh_decay_power=0.7, lr_schedule="cosine")
    configs = {
        "base": dataclasses.replace(_optimizer(), **sched),
        "plain": dataclasses.replace(_optimizer(gate_router_weight_decay=0.0), **sched),
        "align": dataclasses.replace(_optimizer(adam_align="muonc"), **sched),
        "align_e4": dataclasses.replace(_optimizer(adam_align="muonc", embed_lr_mult=4.0), **sched),  # node aae
    }
    labels = {name: _leaves(cfg.create_mask(params)) for name, cfg in configs.items()}
    moved = sorted(k for k, v in labels["align"].items() if v != labels["base"][k])
    assert moved and all(labels["align"][k] == ADAMC_ADAM_GROUP for k in moved), moved
    assert any("token_embed" in k for k in moved) and any(k.endswith(".router") for k in moved), moved
    assert all("token_embed" in k or k.endswith(".router") for k in moved), moved
    # node aae: only token_embed moves on (to adamc_embed); every other leaf keeps aam's label.
    e4_moved = sorted(k for k, v in labels["align_e4"].items() if v != labels["align"][k])
    assert e4_moved and all("token_embed" in k and labels["align_e4"][k] == ADAMC_EMBED_GROUP for k in e4_moved)
    adam_leaves = [k for k, v in labels["base"].items() if v in _ADAM_LABELS and k not in moved]
    other = [k for k in labels["base"] if k not in moved and k not in adam_leaves]
    flat = _leaves(params)
    assert any(flat[k].ndim >= 2 for k in adam_leaves) and any(flat[k].ndim < 2 for k in adam_leaves)
    adam_lr = configs["align"].lr_scheduler(total, override_lr=configs["align"].adam_lr)
    peak = configs["align"].adam_lr
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {name: cfg.build(total) for name, cfg in configs.items()}
        states = {name: jax.jit(tx.init)(params) for name, tx in txs.items()}
        steps = {name: jax.jit(tx.update) for name, tx in txs.items()}
        decayed = 0
        for k in range(total):
            out = {}
            for name in configs:
                upd, states[name] = steps[name](grads, states[name], params)
                out[name] = _leaves(upd)
            lr = float(adam_lr(k))
            for leaf in other:
                np.testing.assert_array_equal(out["align"][leaf], out["base"][leaf], err_msg=f"step {k} {leaf}")
            for leaf in labels["align"]:
                if leaf in e4_moved:
                    # AdamC at 4 x the Adam LR: 4 x plain Adam's update minus (4 lr)^2 / (4 peak) lambda p.
                    p = np.asarray(flat[leaf], np.float64)
                    want = 4.0 * np.asarray(out["plain"][leaf], np.float64)
                    want -= 4.0 * lr * lr / peak * MUONC_ADAMC_DECAY * p
                    np.testing.assert_allclose(out["align_e4"][leaf], want, rtol=2e-5, atol=1e-9,
                                               err_msg=f"step {k} e4 {leaf}")
                elif labels["align"][leaf] == ADAMC_ADAM_GROUP:
                    # The router weights share a group whose membership changed: same math, different fusion.
                    np.testing.assert_allclose(out["align_e4"][leaf], out["align"][leaf], rtol=1e-6, atol=1e-12,
                                               err_msg=f"step {k} {leaf}")
                else:
                    np.testing.assert_array_equal(out["align_e4"][leaf], out["align"][leaf], err_msg=f"step {k} {leaf}")
            for leaf in adam_leaves:
                p = np.asarray(flat[leaf], np.float64)
                want = np.asarray(out["plain"][leaf], np.float64) - (lr * MUONC_ADAMW_DECAY * p if p.ndim >= 2 else 0.0)
                np.testing.assert_allclose(out["align"][leaf], want, rtol=2e-5, atol=1e-9, err_msg=f"step {k} {leaf}")
                decayed += int(p.ndim >= 2 and lr > 0)
            for leaf in moved:
                p = np.asarray(flat[leaf], np.float64)
                want = np.asarray(out["plain"][leaf], np.float64) - lr * lr / peak * MUONC_ADAMC_DECAY * p
                np.testing.assert_allclose(out["align"][leaf], want, rtol=2e-5, atol=1e-9, err_msg=f"step {k} {leaf}")
    assert decayed > 0
    print(f"adam_align checked over {total} steps: {len(moved)} AdamC leaves {moved}, {len(adam_leaves)} Adam leaves, "
          f"{len(other)} other leaves bitwise")


@pytest.mark.timeout(1800)
def test_adam_align_matches_x0281_rules():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_adam_align as t; "
        "t.check_adam_align()",
        device_count=2,
    )
