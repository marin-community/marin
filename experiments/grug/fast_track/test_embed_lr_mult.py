# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Proposer j13431: ``embed_lr_mult`` (token_embed's LR alone, as a multiple of the Adam-group LR).

Over a short schedule with fixed parameters and gradients on the MuonH recipe: (1) moving token_embed to its own group
with the Adam group's moments (``embed_optimizer=ademamix``) at multiplier 1 gives the recipe's update on every leaf;
(2) multiplier m scales token_embed's update by exactly m and leaves every other leaf bitwise; (3) validation refuses a
multiplier with token_embed still in the shared group. Two CPU devices, dense MLPs, jitted on the mesh, as
test_muonw's checks."""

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

_MULT = 4.0


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def test_validation():
    with pytest.raises(ValueError):
        _optimizer(embed_lr_mult=2.0)  # token_embed still in the shared adam group
    with pytest.raises(ValueError):
        _optimizer(embed_optimizer="ademamix", embed_lr_mult=0.0)
    assert _optimizer().embed_lr_mult == 1.0


def check_embed_lr_mult() -> None:
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    total = 12
    sched = dict(warmup=2, muonh_decay_power=0.7, lr_schedule="cosine")
    configs = {
        "base": dataclasses.replace(_optimizer(), **sched),
        "g1": dataclasses.replace(_optimizer(embed_optimizer="ademamix"), **sched),
        "gm": dataclasses.replace(_optimizer(embed_optimizer="ademamix", embed_lr_mult=_MULT), **sched),
    }
    labels = {name: _leaves(cfg.create_mask(params)) for name, cfg in configs.items()}
    emb = [k for k, v in labels["g1"].items() if v == "embed"]
    assert emb and all("token_embed" in k for k in emb), emb
    assert all(labels["base"][k] == "adam" for k in emb)
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {name: cfg.build(total) for name, cfg in configs.items()}
        states = {name: jax.jit(tx.init)(params) for name, tx in txs.items()}
        steps = {name: jax.jit(tx.update) for name, tx in txs.items()}
        emb_nonzero = 0
        for k in range(total):
            out = {}
            for name in configs:
                upd, states[name] = steps[name](grads, states[name], params)
                out[name] = _leaves(upd)
            for leaf in labels["base"]:
                b, g, m = (np.asarray(out[n][leaf]) for n in ("base", "g1", "gm"))
                np.testing.assert_allclose(g, b, rtol=1e-6, atol=1e-12, err_msg=f"step {k} {leaf}: own group != recipe")
                if leaf in emb:
                    np.testing.assert_allclose(m, _MULT * g, rtol=1e-5, atol=1e-12, err_msg=f"step {k} {leaf}")
                    emb_nonzero += int(np.abs(g).max() > 1e-20)
                else:
                    np.testing.assert_array_equal(m, g, err_msg=f"step {k} {leaf} not bitwise")
    assert emb_nonzero > 0
    print(f"embed_lr_mult checked: {emb} x{_MULT} over {total} steps ({emb_nonzero} nonzero); "
          f"{len(labels['base']) - len(emb)} other leaves bitwise")


@pytest.mark.timeout(1800)
def test_embed_lr_mult_scales_token_embed_alone():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_embed_lr_mult as t; "
        "t.check_embed_lr_mult()",
        device_count=2,
    )


def test_env_helpers():
    from experiments.belay_loop.speedrun_arm import embed_lr_mult_extras, embed_lr_mult_from_env

    assert embed_lr_mult_from_env({}) is None
    assert embed_lr_mult_from_env({"EMBED_LR_MULT": "4"}) == 4.0
    with pytest.raises(ValueError):
        embed_lr_mult_from_env({"EMBED_LR_MULT": "0"})
    extra, suffix = embed_lr_mult_extras(("a=1",), 4.0)
    assert extra == ("a=1", "embed_optimizer=ademamix", "embed_lr_mult=4.0") and suffix == "-el4"
