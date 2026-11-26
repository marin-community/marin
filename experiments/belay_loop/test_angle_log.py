# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""q0277 angle logging (experiments/grug/fast_track/angle_log.py): the per-slice angle equals the arccos definition,
and the hook on the real toy optimizer logs W&B rows and a .jsonl that survives a resume."""

import json
import math

import numpy as np
import pytest


def test_angles_match_arccos_definition():
    from experiments.grug.fast_track.angle_log import _angles, slice_angles_numpy

    rng = np.random.default_rng(0)
    for shape in ((64, 32), (4, 16, 8)):
        a = rng.standard_normal(shape).astype(np.float32)
        for scale in (1e-3, 3e-2, 0.5):
            b = (a * 1.7 + scale * rng.standard_normal(shape)).astype(np.float32)  # size change does not count
            (got_angle, got_norm), = [tuple(np.asarray(x).reshape(-1) for x in pair) for pair in _angles([a], [b])]
            want_angle, want_norm = slice_angles_numpy(a, b)
            np.testing.assert_allclose(got_angle, want_angle, rtol=2e-3)
            np.testing.assert_allclose(got_norm, want_norm, rtol=1e-5)
            assert got_angle.size == (1 if len(shape) == 2 else shape[0])
    same = _angles([a], [a * 3.0])[0][0]
    assert float(np.max(np.asarray(same))) < 1e-3  # pure rescale: (near) zero angle


def check_angle_hook(tmp: str) -> None:
    """Toy dense model, nonsi + tl-d optimizer, 23 real updates on two CPU devices."""
    from types import SimpleNamespace

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import levanter.tracker
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track import angle_log
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    logged: list = []
    levanter.tracker.log = lambda metrics, step=None, **kw: logged.append((step, dict(metrics)))
    total, every = 23, 10
    import os

    os.makedirs(f"{tmp}/mirror", exist_ok=True)  # (object stores need no directory)
    url = f"{tmp}/angles.jsonl,{tmp}/mirror/angles.jsonl"  # keep/ copy plus the read's mirror
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    cfg = _optimizer(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=15)
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
        params = eqx.filter(model, eqx.is_array)
        tx = cfg.build(total)
        state = jax.jit(tx.init)(params)
        update = jax.jit(tx.update)
        grad_of = jax.jit(lambda ps, t: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + t), ps))
        hook = angle_log.make_angle_hook(cfg, every, url, total, flush=1)
        history = {0: _leaves(params)}
        for t in range(total):
            updates, state = update(grad_of(params, float(t)), state, params)
            params = eqx.apply_updates(params, updates)
            history[t + 1] = _leaves(params)
            if t + 1 == 15:  # a resume: a fresh hook reloads the rows measured before step 15
                hook = angle_log.make_angle_hook(cfg, every, url, total, flush=1)
            hook(SimpleNamespace(state=SimpleNamespace(model=params, opt_state=state), next_step=t + 1, step=t))
    labels = _leaves(cfg.create_mask(params))
    rows = [json.loads(line) for line in open(f"{tmp}/angles.jsonl") if line.strip()]
    assert open(f"{tmp}/mirror/angles.jsonl").read() == open(f"{tmp}/angles.jsonl").read()
    assert [r["step"] for r in rows] == [10, 20], [r["step"] for r in rows]
    assert [s for s, _ in logged if any(k.startswith("angle/") for k in _)] == [10, 20]
    for r in rows:
        hidden = head = 0
        for sl in r["slices"].values():
            if sl["label"] == "adamh":
                head += 1
            else:
                hidden += 1
            assert all(0.0 <= a < 0.5 for a in sl["angle"]) and all(n > 0 for n in sl["norm"])
        assert hidden > 0 and head > 0, (hidden, head)
    # exact check against the arccos definition on every logged leaf of the step-20 row
    keys = [k for k, lab in labels.items() if lab in angle_log.ANGLE_LABELS]
    got = sorted(a for sl in rows[1]["slices"].values() for a in sl["angle"])
    want = sorted(a for k in keys for a in angle_log.slice_angles_numpy(np.asarray(history[20][k]),
                                                                        np.asarray(history[21][k]))[0])  # fmt: skip
    np.testing.assert_allclose(got, want, rtol=5e-3, atol=1e-6)
    assert any(a > 0 for a in got)
    w = [m for s, m in logged if s is not None and "angle/hidden_median" in m]
    assert len(w) == 2 and all(math.isfinite(m["angle/hidden_median"]) for m in w)
    print("angle hook: rows", [r["step"] for r in rows], "slices", len(rows[1]["slices"]))


@pytest.mark.timeout(1800)
def test_angle_hook(tmp_path):
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_angle_log as t; t.check_angle_hook({str(tmp_path)!r})",
        device_count=2,
    )
