# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node hys (optimizer.hyb_group2 = swap_head / swap_fallback): hyb's group 2 split into the head (2h) and the
fallbacks (2f) is exact.

With a gradient that is elementwise in each leaf's own parameters (so no group's trajectory can depend on another
group's), over 24 real updates from each config's own initial parameters (``scale_initial_params``):
  - hyb-an (WN carrier, fallbacks swapped): matrices and head bitwise the WN control, fallbacks bitwise hyb-a's;
  - hyb-ah (WN carrier, head swapped): matrices and fallbacks bitwise the WN control, head bitwise hyb-a's;
  - hyb-bn (C carrier, fallbacks swapped): matrices and head bitwise the bar, fallbacks bitwise hyb-b's;
  - hyb-bh (C carrier, head swapped): matrices and fallbacks bitwise the bar, head bitwise hyb-b's;
  - hyb-an's and hyb-bh's head keep their starting Frobenius norm at every update (the AdamH sphere), while the AdamW
    head's norm moves (so the head rule really differs);
  - the angle-path logger leaves the split cells bitwise; the head part is exactly the output_proj leaf.
"""

import dataclasses

import numpy as np
import pytest

from experiments.belay_loop.test_hyb import _HYB_A, _HYB_B, _MUONC_TLD, _NONSI_TLD, START, TOTAL

_HYB_AN = {**_HYB_A, "hyb_group2": "swap_fallback"}
_HYB_AH = {**_HYB_A, "hyb_group2": "swap_head"}
_HYB_BN = {**_HYB_B, "hyb_group2": "swap_fallback"}
_HYB_BH = {**_HYB_B, "hyb_group2": "swap_head"}
SPHERE_RTOL = 1e-5


def check_optimizer() -> None:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import HYB_HEAD_LABELS, HYB_MATRIX_LABELS
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params0 = eqx.filter(model, eqx.is_array)

    def cfg_of(settings):
        return dataclasses.replace(_optimizer(**settings, matrix_anneal_start=START), warmup=2)

    def run(cfg):
        tx = cfg.build(TOTAL)
        out = []
        with jax.set_mesh(mesh):
            params = cfg.scale_initial_params(params0)
            out.append({k: np.asarray(v) for k, v in _leaves(params).items()})
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            grad_of = jax.jit(lambda ps, t: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + t) + 0.002 * p, ps))
            for t in range(TOTAL):
                updates, state = update(grad_of(params, float(t)), state, params)
                params = eqx.apply_updates(params, updates)
                out.append({k: np.asarray(v) for k, v in _leaves(params).items()})
        return out

    cfgs = {"wn": cfg_of(_NONSI_TLD), "bar": cfg_of(_MUONC_TLD), "hyb-a": cfg_of(_HYB_A), "hyb-b": cfg_of(_HYB_B),
            "hyb-an": cfg_of(_HYB_AN), "hyb-ah": cfg_of(_HYB_AH), "hyb-bn": cfg_of(_HYB_BN),
            "hyb-bh": cfg_of(_HYB_BH), "hyb-an-log": cfg_of({**_HYB_AN, "angle_path": "log"}),
            "hyb-ah-log": cfg_of({**_HYB_AH, "angle_path": "log"})}  # fmt: skip
    labels = {name: _leaves(c.create_mask(params0)) for name, c in cfgs.items()}
    keys = sorted(labels["wn"])
    g1 = {k for k in keys if labels["wn"][k] in HYB_MATRIX_LABELS}
    head = {k for k in keys if labels["wn"][k] in HYB_HEAD_LABELS}
    fall = set(keys) - g1 - head
    assert g1 and head and fall, (len(g1), len(head), len(fall))
    assert all("output_proj" in k.lower() or "lm_head" in k.lower() for k in head), sorted(head)
    for name in ("hyb-an", "hyb-ah"):
        assert labels[name] == labels["wn"], name
    for name in ("hyb-bn", "hyb-bh"):
        assert labels[name] == labels["bar"], name
    traj = {name: run(c) for name, c in cfgs.items()}

    def same_leaves(a, b, leaves, what):
        for t in range(TOTAL + 1):
            for k in leaves:
                x, y = traj[a][t][k], traj[b][t][k]
                if not np.array_equal(x, y):
                    diff = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
                    raise AssertionError(f"{what}: {a} vs {b} differ at update {t} leaf {k} (max |diff| {diff})")

    same_leaves("hyb-an", "wn", g1 | head, "hyb-an matrices+head = WN")
    same_leaves("hyb-an", "hyb-a", fall, "hyb-an fallbacks = hyb-a (bar)")
    same_leaves("hyb-ah", "wn", g1 | fall, "hyb-ah matrices+fallbacks = WN")
    same_leaves("hyb-ah", "hyb-a", head, "hyb-ah head = hyb-a (bar)")
    same_leaves("hyb-bn", "bar", g1 | head, "hyb-bn matrices+head = bar")
    same_leaves("hyb-bn", "hyb-b", fall, "hyb-bn fallbacks = hyb-b (WN)")
    same_leaves("hyb-bh", "bar", g1 | fall, "hyb-bh matrices+fallbacks = bar")
    same_leaves("hyb-bh", "hyb-b", head, "hyb-bh head = hyb-b (WN)")
    same_leaves("hyb-an-log", "hyb-an", keys, "angle-path logger on hyb-an")
    same_leaves("hyb-ah-log", "hyb-ah", keys, "angle-path logger on hyb-ah")

    def norms(name):
        return [{k: float(np.linalg.norm(traj[name][t][k].astype(np.float64))) for k in head} for t in range(TOTAL + 1)]

    for name in ("hyb-an", "hyb-bh", "wn"):
        n = norms(name)
        for t in range(TOTAL + 1):
            for k in head:
                rel = abs(n[t][k] - n[0][k]) / n[0][k]
                assert rel <= SPHERE_RTOL, f"{name}: head {k} left its sphere at update {t} (rel {rel:.2e})"
    moved = max(abs(norms("hyb-ah")[TOTAL][k] - norms("hyb-ah")[0][k]) / norms("hyb-ah")[0][k] for k in head)
    assert moved > 10 * SPHERE_RTOL, f"the AdamW head's norm did not move ({moved:.2e}): the test is not live"

    def differ(a, b, leaves):
        return sum(not np.array_equal(traj[a][TOTAL][k], traj[b][TOTAL][k]) for k in leaves)

    nh, nf = differ("wn", "bar", head), differ("wn", "bar", fall)
    assert nh > 0 and nf > 0, (nh, nf)
    print(f"hys exact: group 1 {len(g1)}, head {len(head)} ({sorted(head)}), fallbacks {len(fall)} leaves; carriers "
          f"differ on {nh} head and {nf} fallback leaves; AdamW head norm moved {moved:.3e}; every split cell bitwise "
          f"its parents over {TOTAL} updates; WN heads on their sphere (rtol {SPHERE_RTOL})", flush=True)  # fmt: skip


@pytest.mark.timeout(3600)
def test_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_hys as t; t.check_optimizer()",
        device_count=2,
    )


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    assert _optimizer(**_HYB_AN).hyb_group2 == "swap_fallback"
    assert _optimizer(**_HYB_BH).hyb_group2 == "swap_head"
    with pytest.raises(ValueError):
        _optimizer(hyb_group2="swap_head")  # plain MuonH: no MuonC side and no radial carrier


def test_labels():
    from experiments.belay_loop.speedrun_arm import ladder_label

    R0 = 2.8284271247461903
    for v in ("hyb-an", "hyb-ah"):
        label, extra = ladder_label(v, 1.0, 0.1, 0.05, 3030, r0_mult=R0)
        assert label == f"{v}-i2.83-a0.05"
        assert "radial_r0_mult=2.8284271247461903" in extra and "muonw_aux_weight_decay=0.05" in extra
        with pytest.raises(ValueError):
            ladder_label(v, 1.0, 0.1, 0.05, 3030, mc_init_mult=R0)
    for v in ("hyb-bn", "hyb-bh"):
        label, extra = ladder_label(v, 1.0, 0.2, 0.05, 3030, mc_init_mult=R0)
        assert label == f"{v}-m1-w0.2-a0.05-x2.83"
        with pytest.raises(ValueError):
            ladder_label(v, 1.0, 0.2, 0.05, 3030, r0_mult=R0)
