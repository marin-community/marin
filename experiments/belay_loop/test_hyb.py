# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node hyb (optimizer.hyb_group2): the parameter-group crossover is exact.

With a gradient that is elementwise in each leaf's own parameters (so no group's trajectory can depend on another
group's), over 24 real updates from each config's own initial parameters (``scale_initial_params``):
  - hyb-a's Muon-matrix leaves (group 1) are bitwise nonsi-tld's, and its other leaves (group 2) bitwise the bar's;
  - hyb-b's group 1 is bitwise the bar's (MuonC + tl-d), its group 2 bitwise nonsi-tld's;
  - ``same`` (both groups from one carrier through the hybrid code) is bitwise that carrier on every leaf;
  - the angle-path logger on a hybrid leaves its updates bitwise (the arms log their per-slice angles);
  - both carriers put the same leaves in group 1, and the group-2 leaves carry the same labels.
"""

import dataclasses

import numpy as np
import pytest

R0 = 2.8284271247461903
_NONSI_TLD = dict(radial_muonh="nonsi", head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_continuous=True,
                  radial_r0_mult=R0)  # fmt: skip
_MUONC_TLD = dict(muonw=True, muonc=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.2,
                  muonw_aux_weight_decay=0.05, head_anneal_power=2.0, matrix_anneal_power=2.0,
                  matrix_anneal_continuous=True, muonw_init_mult=R0)  # fmt: skip
# hyb-a: WN's carrier and matrices, the bar's group-2 fields; hyb-b: the bar's carrier and matrices, WN's group 2
# (whose fields are the recipe defaults the bar's config also has).
_HYB_A = {**_NONSI_TLD, "muonw_aux_weight_decay": 0.05, "hyb_group2": "swap"}
_HYB_B = {**_MUONC_TLD, "hyb_group2": "swap"}
TOTAL, START = 24, 14


def check_optimizer() -> None:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import HYB_MATRIX_LABELS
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
        """Every parameter leaf after each of ``TOTAL`` real updates, from the config's own initial parameters."""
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
            "same-wn": cfg_of({**_NONSI_TLD, "hyb_group2": "same"}),
            "same-bar": cfg_of({**_MUONC_TLD, "hyb_group2": "same"}),
            "hyb-a-log": cfg_of({**_HYB_A, "angle_path": "log"}), "hyb-b-log": cfg_of({**_HYB_B, "angle_path": "log"})}
    labels = {name: _leaves(c.create_mask(params0)) for name, c in cfgs.items()}
    g1 = {name: {k for k, lab in lab_.items() if lab in HYB_MATRIX_LABELS} for name, lab_ in labels.items()}
    keys = sorted(labels["wn"])
    assert g1["wn"] == g1["bar"] and g1["wn"], "both carriers must put the same leaves in group 1"
    g2 = [k for k in keys if k not in g1["wn"]]
    assert g2
    assert all(labels["wn"][k] == labels["bar"][k] for k in g2), "group-2 labels differ between carriers"
    assert labels["hyb-a"] == labels["wn"] and labels["hyb-b"] == labels["bar"]  # each hybrid keeps its carrier's mask
    traj = {name: run(c) for name, c in cfgs.items()}
    # the starting sizes differ (r0 x2.83 on WN's learned-radius slices, x2.83 on every MuonC slice): the test is live
    assert any(not np.array_equal(traj["wn"][0][k], traj["bar"][0][k]) for k in g1["wn"])

    def same_leaves(a, b, leaves, what):
        worst = 0.0
        for t in range(TOTAL + 1):
            for k in leaves:
                x, y = traj[a][t][k], traj[b][t][k]
                if not np.array_equal(x, y):
                    worst = max(worst, float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))))
                    raise AssertionError(f"{what}: {a} vs {b} differ at update {t} leaf {k} (max |diff| {worst})")

    def differ(a, b, leaves):
        return sum(not np.array_equal(traj[a][TOTAL][k], traj[b][TOTAL][k]) for k in leaves)

    same_leaves("hyb-a", "wn", g1["wn"], "hyb-a group 1 = WN")
    same_leaves("hyb-a", "bar", g2, "hyb-a group 2 = bar")
    same_leaves("hyb-b", "bar", g1["wn"], "hyb-b group 1 = bar")
    same_leaves("hyb-b", "wn", g2, "hyb-b group 2 = WN")
    same_leaves("same-wn", "wn", keys, "same-wn = WN")
    same_leaves("same-bar", "bar", keys, "same-bar = bar")
    same_leaves("hyb-a-log", "hyb-a", keys, "angle-path logger on hyb-a")
    same_leaves("hyb-b-log", "hyb-b", keys, "angle-path logger on hyb-b")
    # the two carriers really differ in both groups, so the crossover changes something on each side
    n1, n2 = differ("wn", "bar", g1["wn"]), differ("wn", "bar", g2)
    assert n1 > 0 and n2 > 0, (n1, n2)
    print(f"hyb exact: group 1 {len(g1['wn'])} leaves, group 2 {len(g2)} leaves; carriers differ on {n1} group-1 and "
          f"{n2} group-2 leaves at the end; every crossover bitwise its parents over {TOTAL} updates", flush=True)


@pytest.mark.timeout(3600)
def test_optimizer():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_hyb as t; t.check_optimizer()",
        device_count=2,
    )


def test_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(**_NONSI_TLD, hyb_group2="bogus")
    with pytest.raises(ValueError):
        _optimizer(hyb_group2="swap")  # plain MuonH: no MuonC side and no radial carrier
    with pytest.raises(ValueError):
        _optimizer(**_HYB_A, angle_path="replay", angle_path_source="x.npz")
    with pytest.raises(ValueError):
        _optimizer(**_HYB_B, elr_clg="log")
    assert _optimizer(**_HYB_A).hyb_group2 == "swap" and _optimizer(**_NONSI_TLD).hyb_group2 is None


def test_labels():
    from experiments.belay_loop.speedrun_arm import ladder_label

    label, extra = ladder_label("hyb-a", 1.0, 0.1, 0.05, 3030, r0_mult=R0)
    assert label == "hyb-a-i2.83-a0.05"
    assert "radial_r0_mult=2.8284271247461903" in extra and "muonw_aux_weight_decay=0.05" in extra
    assert any(e.startswith("matrix_anneal_start=") for e in extra)
    label, extra = ladder_label("hyb-b", 1.0, 0.2, 0.05, 3030, mc_init_mult=R0)
    assert label == "hyb-b-m1-w0.2-a0.05-x2.83"
    assert {"muonw_lr_mult=1.0", "muonw_matrix_weight_decay=0.2", "muonw_init_mult=2.8284271247461903"} <= set(extra)
    with pytest.raises(ValueError):
        ladder_label("hyb-a", 1.0, 0.1, 0.05, 3030, mc_init_mult=R0)
    with pytest.raises(ValueError):
        ladder_label("hyb-b", 1.0, 0.2, 0.05, 3030, r0_mult=R0)
