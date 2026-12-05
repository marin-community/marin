# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node nrp: ``radial_norm_replay`` (a MuonH sphere radius per slice from another run's norm table).

On a tiny MoE with fixed parameters and gradients over a short schedule, against the frozen-radius softcap carrier
(the same angular LR, radius fixed): (1) the replay adds ``kda_beta`` to the learned-radius set and changes no other
label; (2) every leaf outside that set takes the frozen run's update bitwise; (3) every replayed slice lands on the
frozen run's sphere point rescaled to the table's norm at that update (linear interpolation on a non-uniform grid,
held past its end); (4) at init every replayed slice is at the table's step-0 norm and every other leaf is untouched.
The optimizer alone (no forward pass), on two CPU devices, as test_adam_align."""

import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.test_radial_muonh import (  # noqa: F401 (fixture)
    _config,
    _optimizer,
)


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def test_validation(tmp_path):
    table = tmp_path / "t.json"
    table.write_text(json.dumps({"steps": [0, 5], "slices": {"a": [1.0, 2.0]}}))
    with pytest.raises(ValueError):
        _optimizer(radial_norm_replay=str(table))  # needs radial_muonh
    for bad in ({"radial_radius_frozen": True}, {"radial_pin": "family"}, {"radial_r0_mult": 2.0}):
        with pytest.raises(ValueError):
            _optimizer(radial_muonh="softcap", radial_muonh_cap=2.0, radial_norm_replay=str(table), **bad)
    from experiments.grug.fast_track.norm_replay import load_replay_table

    for bad in ({"steps": [1, 5], "slices": {"a": [1.0, 2.0]}}, {"steps": [0, 5], "slices": {"a": [1.0, -2.0]}},
                {"steps": [0, 5], "slices": {"a": [1.0]}}):
        table.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_replay_table(str(table))


def test_env_helper():
    from experiments.belay_loop.speedrun_arm import norm_replay_extras

    assert norm_replay_extras(("a=1",), {}) == (("a=1",), "")
    extra, suffix = norm_replay_extras(("a=1",), {"RADIAL_NORM_REPLAY": "norm_replay_x0287v2_d768.json"})
    assert extra == ("a=1", "radial_norm_replay=norm_replay_x0287v2_d768.json") and suffix == "-nrpx0287v2_d768"
    with pytest.raises(ValueError):
        norm_replay_extras((), {"RADIAL_NORM_REPLAY": "missing_table.json"})


def check_norm_replay(table_file: str) -> None:
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.psn_radius import learned_slices, slice_keys
    from experiments.grug.fast_track.radial_muonh import leaf_name

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=False), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    sched = dict(warmup=2, muonh_decay_power=0.7, lr_schedule="cosine")
    radial = dict(radial_muonh="softcap", radial_muonh_cap=2.0)
    frozen_cfg = dataclasses.replace(_optimizer(radial_radius_frozen=True, **radial), **sched)
    # The table: every replayed slice's own norm times a smooth factor, on a non-uniform grid ending before the run.
    probe = dataclasses.replace(_optimizer(**radial), **sched)
    probe_mask = jax.tree.map(lambda l: "kda_beta_radial" if l == "kda_beta" else l, probe.create_mask(params))
    keys = learned_slices(params, probe_mask, ("muonh_radial", "kda_beta_radial"))
    flat = {leaf_name(path): p for path, p in jax.tree_util.tree_flatten_with_path(params)[0]}
    grid = [0, 1, 3, 7, 10]
    slices = {}
    for j, key in enumerate(sorted(keys)):
        name, i = keys[key]
        x = np.asarray(flat[name.lower()], np.float64)
        n0 = float(np.linalg.norm(x if i < 0 else x[i]))
        slices[key] = [n0 * (1.6 + 0.4 * np.sin(0.7 * s + j)) for s in grid]
    with open(table_file, "w") as f:
        json.dump({"source": "test", "steps": grid, "slices": slices}, f)
    replay_cfg = dataclasses.replace(_optimizer(radial_norm_replay=table_file, **radial), **sched)
    lab_f, lab_r = _leaves(frozen_cfg.create_mask(params)), _leaves(replay_cfg.create_mask(params))
    moved = sorted(k for k in lab_r if lab_r[k] != lab_f[k])
    assert moved and all(lab_f[k] == "kda_beta" and lab_r[k] == "kda_beta_radial" for k in moved), moved
    replayed = [k for k, v in lab_r.items() if v in ("muonh_radial", "kda_beta_radial")]
    other = [k for k in lab_r if k not in replayed]
    assert any(lab_r[k] == "muonh_radial" for k in replayed)
    named = {jax.tree_util.keystr(path): leaf_name(path) for path, _ in jax.tree_util.tree_flatten_with_path(params)[0]}

    def table_norms(k, step):
        name = named[k]
        return np.asarray([np.interp(step, grid, slices[s]) for s in slice_keys(name, tuple(flat[name].shape))])

    def slice_norms(x):
        x = np.asarray(x, np.float64)
        return np.linalg.norm(x.reshape(1, -1) if x.ndim == 2 else x.reshape(x.shape[0], -1), axis=1)

    # (4) init
    with jax.set_mesh(mesh):
        init = _leaves(jax.jit(replay_cfg.scale_initial_params)(params))
    p_leaves = _leaves(params)
    for k in replayed:
        np.testing.assert_allclose(slice_norms(init[k]), table_norms(k, 0), rtol=1e-5, err_msg=k)
    for k in other:
        np.testing.assert_array_equal(init[k], p_leaves[k], err_msg=k)

    total = 12
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {"frozen": frozen_cfg.build(total), "replay": replay_cfg.build(total)}
        states = {n: jax.jit(tx.init)(params) for n, tx in txs.items()}
        steps = {n: jax.jit(tx.update) for n, tx in txs.items()}
        for step in range(total + 2):  # two updates past the run's end and past the table's last grid step
            out = {}
            for n in txs:
                upd, states[n] = steps[n](grads, states[n], params)
                out[n] = _leaves(upd)
            for k in other:
                np.testing.assert_array_equal(out["replay"][k], out["frozen"][k], err_msg=f"step {step} {k}")
            for k in replayed:
                p = np.asarray(p_leaves[k], np.float64)
                sphere = p + np.asarray(out["frozen"][k], np.float64)
                got = p + np.asarray(out["replay"][k], np.float64)
                want_norm = table_norms(k, step + 1)
                np.testing.assert_allclose(slice_norms(got), want_norm, rtol=2e-5, err_msg=f"step {step} {k} norm")
                scale = (want_norm / slice_norms(sphere)).reshape((-1,) + (1,) * (p.ndim - 1)) if p.ndim > 2 \
                    else want_norm[0] / slice_norms(sphere)[0]
                np.testing.assert_allclose(got, sphere * scale, rtol=1e-4, atol=1e-6 * np.abs(p).max(),
                                           err_msg=f"step {step} {k} direction")
    print(f"norm replay checked over {total + 2} updates: {len(replayed)} replayed leaves ({len(moved)} kda_beta), "
          f"{len(other)} other leaves bitwise")


@pytest.mark.timeout(1800)
def test_norm_replay_follows_the_table(tmp_path):
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    table = str(tmp_path / "replay.json")
    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_norm_replay as t; "
        f"t.check_norm_replay({table!r})",
        device_count=2,
    )
