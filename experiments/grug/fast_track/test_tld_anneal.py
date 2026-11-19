# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""tl-d's anneal rules on the recipe's MuonH (belay-wn node ltd): the schedules, which groups they reach, and that
with the anneals off (power 1) the optimizer is lad4's softcap bit for bit."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.optimizer import power_anneal_schedule
from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer

_TOTAL = 20
_WARMUP = 2
_START = 8
_SOFTCAP = dict(radial_muonh="softcap", radial_muonh_cap=2.0)


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def test_schedule_rule():
    """head = peak s^2 over the run; matrix factor 1 before the start and s / s(start) from it (continuous s^2)."""
    cfg = dataclasses.replace(_optimizer(**_SOFTCAP), warmup=_WARMUP)
    lr = cfg.lr_scheduler(_TOTAL)
    peak = cfg.learning_rate
    assert power_anneal_schedule(lr, peak, 1.0) is lr
    assert power_anneal_schedule(lr, peak, 1.0, _START) is lr
    head = power_anneal_schedule(lr, peak, 2.0)
    angle = power_anneal_schedule(lr, peak, 2.0, _START, True)
    literal = power_anneal_schedule(lr, peak, 2.0, _START, False)
    s_start = float(lr(_START)) / peak
    rows = []
    for t in range(_TOTAL):
        s = float(lr(t)) / peak
        np.testing.assert_allclose(float(head(t)), peak * s * s, rtol=1e-6, atol=1e-12)
        factor = 1.0 if t < _START else s / s_start
        np.testing.assert_allclose(float(angle(t)), float(lr(t)) * factor, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(float(literal(t)), float(lr(t)) * (1.0 if t < _START else s), rtol=1e-6, atol=1e-12)
        rows.append((t, round(s, 5), round(float(head(t)) / peak, 5), round(factor, 5)))
    print("tl-d schedule (t, s, head/peak, matrix factor):", rows)
    assert float(angle(_START)) == pytest.approx(float(lr(_START)))  # continuous at the start


def test_validation():
    # node lmca: the anneals are allowed on the MuonW/MuonC path too (test_lmca_anneal.py checks them there).
    assert _optimizer(muonw=True, head_anneal_power=2.0).anneal_on
    with pytest.raises(ValueError):
        _optimizer(**_SOFTCAP, matrix_anneal_power=0.0)
    assert not _optimizer(**_SOFTCAP).anneal_on
    assert not _optimizer(**_SOFTCAP, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=7).anneal_on
    assert _optimizer(**_SOFTCAP, head_anneal_power=2.0).anneal_on


def _radial_s(state):
    from experiments.grug.fast_track.radial_muonh import RadialMuonHState

    nodes = [x for x in jax.tree_util.tree_leaves(state, is_leaf=lambda x: isinstance(x, RadialMuonHState))
             if isinstance(x, RadialMuonHState)]  # fmt: skip
    return [np.asarray(leaf) for node in nodes for leaf in jax.tree_util.tree_leaves(node.s)]


def check_tld_updates(settings=None, name="tl-d", require=("adamh", "muonh", "muonh_radial")) -> None:
    """Every update step of softcap, softcap with the anneal flags at power 1, and tl-d (both powers 2, start 8 of
    20) on fixed parameters and gradients. Two CPU devices and dense MLPs, jitted on the mesh, as the recipe's
    train-step checks (the MoE experts' distributed Newton-Schulz needs a GPU kernel). Node lna: ``settings`` swaps
    the base radial form (nonsi), ``require`` names the groups that must be annealed."""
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
    base_cfg = dataclasses.replace(_optimizer(**(_SOFTCAP if settings is None else settings)), warmup=_WARMUP)
    configs = {
        "softcap": base_cfg,
        "p1": dataclasses.replace(base_cfg, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=_START),
        "tld": dataclasses.replace(
            base_cfg, head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=_START,
            matrix_anneal_continuous=True,
        ),
    }  # fmt: skip
    labels = _leaves(base_cfg.create_mask(params))
    for cfg in configs.values():  # the anneals leave the group routing (radial / frozen set) unchanged
        assert _leaves(cfg.create_mask(params)) == labels
    assert {"muonh", "muonh_radial", "adamh"} <= set(labels.values()), sorted(set(labels.values()))
    runs = {}
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        for name, cfg in configs.items():
            tx = cfg.build(_TOTAL)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            steps = []
            for _ in range(_TOTAL):
                updates, state = update(grads, state, params)
                # optax stores the hyperparameters an update used in the state it returns.
                hyper = {k: float(v) for k, v in state.hyperparams.items()}
                steps.append((hyper, {k: np.asarray(v) for k, v in _leaves(updates).items()}, _radial_s(state)))
            runs[name] = steps
    peak = base_cfg.learning_rate
    lr = base_cfg.lr_scheduler(_TOTAL)
    s_start = float(lr(_START)) / peak
    differ = {}
    for t in range(_TOTAL):
        (h0, u0, r0), (h1, u1, r1), (h2, u2, r2) = runs["softcap"][t], runs["p1"][t], runs["tld"][t]
        # Anneals off: lad4's softcap, bit for bit (updates, radius state and injected hyperparameters).
        assert h1 == h0
        for k in u0:
            np.testing.assert_array_equal(u1[k], u0[k], err_msg=f"power-1 differs at step {t}: {k}")
        for a, b in zip(r1, r0, strict=True):
            np.testing.assert_array_equal(a, b)
        # tl-d: injected schedules are the stated rule.
        s = h0["learning_rate"] / peak
        np.testing.assert_allclose(h2["head_lr"], peak * s * s, rtol=1e-6, atol=1e-12)
        factor = 1.0 if t < _START else s / s_start
        np.testing.assert_allclose(h2["angle_lr"], h0["learning_rate"] * factor, rtol=1e-6, atol=1e-12)
        assert h2["learning_rate"] == h0["learning_rate"] and h2["adam_lr"] == h0["adam_lr"]
        # The learned log-radius keeps its unannealed rate: same radius state as softcap at every step.
        for a, b in zip(r2, r0, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
        for k, label in labels.items():
            same = bool(np.array_equal(u2[k], u0[k]))
            if label in ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial"):
                expect_same = t <= _START or abs(factor - 1.0) < 1e-6
            elif label == "adamh":
                expect_same = s == 0.0 or abs(s - 1.0) < 1e-6 or not np.any(u0[k])  # float32 s at warmup end
            else:
                expect_same = True
            if expect_same:
                # float32-level rounding (r1186: 1e-8 at the start step) is accepted below 1e-7 absolute (plan node lmca).
                np.testing.assert_allclose(u2[k], u0[k], rtol=1e-6, atol=1e-7, err_msg=f"step {t} {label} {k}")
            else:
                assert not same, f"step {t}: {label} {k} should be annealed (s={s}, factor={factor})"
                differ.setdefault(label, set()).add(t)
        if t > _START and factor < 1.0:
            # The sphere step of a frozen (plain MuonH) slice is lr x a unit-norm direction: annealed by the factor.
            for k, label in labels.items():
                if label == "muonh" and np.any(u0[k]):
                    ratio = np.linalg.norm(u2[k]) / np.linalg.norm(u0[k])
                    assert 0.5 * factor < ratio < 1.5 * factor + 1e-6, (t, k, ratio, factor)
    print(f"{name} updates: annealed groups and their steps:", {k: sorted(v) for k, v in differ.items()})
    assert all(differ.get(group) for group in require), (require, sorted(differ))
    for group in set(differ) - {"adamh"}:
        assert min(differ[group]) > _START, (group, sorted(differ[group]))


@pytest.mark.timeout(1800)
def test_tld_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_tld_anneal as t; t.check_tld_updates()",
        device_count=2,
    )
