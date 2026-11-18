# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lmca: tl-d's head and late matrix anneals on lad4's MuonW/MuonC port (as KMA's AnnealMuonCConfig, mcs).

Checked over a whole short schedule (warmup, then the recipe's cosine with decay power 0.7), fixed params and grads:
- anneals off (power 1): lad4's MuonC bit for bit (updates and injected hyperparameters);
- MuonC off: the injected head / matrix schedules are exactly tl-d's (ltd2's softcap + anneals), and every group's
  update is MuonW's scaled by its schedule ratio (matrices by the matrix factor, the AdamW head by s(t));
- MuonC + anneals: matrices follow ``-lr'_m (O + lambda (lr'_t / lr_max) W)`` with ``lr'`` the annealed LR, the head
  is the annealed MuonW head, every Adam group is unchanged.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.optimizer import KDA_BETA_LR_MULT
from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer

_TOTAL = 20
_WARMUP = 2
_START = 8
_MUONC = dict(muonw=True, muonc=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.1, muonw_aux_weight_decay=0.05)
_ANNEAL = dict(head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=_START, matrix_anneal_continuous=True)
_ATOL = 1e-7  # the node's float32-level tolerance (absolute)


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _cfg(**kw):
    return dataclasses.replace(_optimizer(**kw), warmup=_WARMUP, muonh_decay_power=0.7, lr_schedule="cosine")


def test_validation():
    assert _cfg(**_MUONC, **_ANNEAL).anneal_on
    assert not _cfg(**_MUONC, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=_START).anneal_on
    with pytest.raises(ValueError):
        _cfg(**_MUONC, head_anneal_power=0.0)


def check_lmca_updates() -> None:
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
    muonw = dict(_MUONC, muonc=False)
    configs = {
        "c": _cfg(**_MUONC),  # lad4's MuonC (lambda 0.1, aux 0.05)
        "c_p1": _cfg(**_MUONC, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=_START),
        "ca": _cfg(**_MUONC, **_ANNEAL),  # lmca: MuonC + tl-d's anneals
        "w": _cfg(**muonw),
        "wa": _cfg(**muonw, **_ANNEAL),  # MuonC off: MuonW + tl-d's anneals
        "tld": _cfg(radial_muonh="softcap", radial_muonh_cap=2.0, **_ANNEAL),  # ltd2's tl-d (MuonH path)
    }
    labels = _leaves(configs["c"].create_mask(params))
    assert labels == _leaves(configs["ca"].create_mask(params))
    p_l = {k: np.asarray(v) for k, v in _leaves(params).items()}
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
                hyper = {k: float(v) for k, v in state.hyperparams.items()}
                steps.append((hyper, {k: np.asarray(v) for k, v in _leaves(updates).items()}))
            runs[name] = steps
    cfg = configs["ca"]
    peak, lam = cfg.learning_rate, cfg.muonw_matrix_weight_decay
    worst = {"p1_vs_c": 0.0, "wa_vs_w": 0.0, "ca_eq": 0.0, "sched_vs_tld": 0.0}
    rows, annealed = [], {}
    for t in range(_TOTAL):
        (hc, uc), (hp, up), (hca, uca) = runs["c"][t], runs["c_p1"][t], runs["ca"][t]
        (hw, uw), (hwa, uwa), (htld, _) = runs["w"][t], runs["wa"][t], runs["tld"][t]
        # (1) anneals off: lad4's MuonC, bitwise.
        assert hp == hc, (t, hp, hc)
        for k in uc:
            np.testing.assert_array_equal(up[k], uc[k], err_msg=f"power-1 MuonC differs at step {t}: {k}")
        # (2) the injected schedules are tl-d's (ltd2's MuonH tl-d) exactly, for MuonW and MuonC alike.
        lr = hc["learning_rate"]
        s = lr / peak
        factor = 1.0 if t < _START else s / (runs["c"][_START][0]["learning_rate"] / peak)
        for h in (hwa, hca):
            assert h["learning_rate"] == lr and h["adam_lr"] == hc["adam_lr"]
            assert h["head_lr"] == htld["head_lr"] and h["angle_lr"] == htld["angle_lr"], (t, h, htld)
            np.testing.assert_allclose(h["head_lr"], peak * s * s, rtol=1e-6, atol=1e-12)
            np.testing.assert_allclose(h["angle_lr"], lr * factor, rtol=1e-6, atol=1e-12)
            worst["sched_vs_tld"] = max(worst["sched_vs_tld"], abs(h["head_lr"] - htld["head_lr"]))
        head_ratio = hwa["head_lr"] / lr if lr > 0 else 0.0
        angle = hca["angle_lr"]
        rows.append((t, round(s, 5), round(hca["head_lr"] / peak, 6), round(factor, 5)))
        for k, label in labels.items():
            p = p_l[k]
            if label in ("muonh", "kda_beta"):
                mult = cfg.muonw_lr_mult * (KDA_BETA_LR_MULT if label == "kda_beta" else 1.0)
                # (3) MuonC off: MuonW's matrix step scaled by the matrix factor (O does not depend on the LR).
                expect_wa = uw[k] * (angle / lr if lr > 0 else 0.0)
                gap = float(np.abs(uwa[k] - expect_wa).max())
                worst["wa_vs_w"] = max(worst["wa_vs_w"], gap)
                np.testing.assert_allclose(uwa[k], expect_wa, rtol=1e-5, atol=_ATOL, err_msg=f"step {t} {k}")
                # (4) MuonC + anneals: -lr'_m (O + lambda lr'/lr_max W), O recovered from MuonW's step.
                lr_m, lr_m_a = lr * mult, angle * mult
                if lr_m > 0:
                    direction = -uw[k] / lr_m - lam * p
                    expect_ca = -lr_m_a * (direction + lam * (angle / peak) * p)
                else:
                    expect_ca = np.zeros_like(p)
                gap = float(np.abs(uca[k] - expect_ca).max())
                worst["ca_eq"] = max(worst["ca_eq"], gap)
                np.testing.assert_allclose(uca[k], expect_ca, rtol=1e-4, atol=_ATOL, err_msg=f"step {t} {k}")
                if t > _START and factor < 1.0 and np.any(uc[k]) and not np.array_equal(uca[k], uc[k]):
                    annealed.setdefault(label, set()).add(t)
            elif label == "adamh":
                # AdamW's whole update (decay included) is lr-scaled: the annealed head is MuonW's head x s(t).
                np.testing.assert_allclose(uwa[k], uw[k] * head_ratio, rtol=1e-5, atol=_ATOL, err_msg=f"step {t} {k}")
                # MuonC does not touch the head: the annealed MuonC head is the annealed MuonW head.
                np.testing.assert_allclose(uca[k], uwa[k], rtol=1e-6, atol=_ATOL, err_msg=f"step {t} {k}")
                if 0 < s < 1 - 1e-6 and np.any(uw[k]):
                    annealed.setdefault("adamh", set()).add(t)
            else:
                # Adam groups: unchanged by the anneals.
                np.testing.assert_allclose(uca[k], uc[k], rtol=1e-6, atol=_ATOL, err_msg=f"step {t} {label} {k}")
                np.testing.assert_allclose(uwa[k], uw[k], rtol=1e-6, atol=_ATOL, err_msg=f"step {t} {label} {k}")
    print("lmca schedule (t, s, head/peak, matrix factor):", rows)
    print("lmca updates: worst abs gaps", worst, "annealed groups and steps:", {k: sorted(v) for k, v in annealed.items()})
    assert annealed.get("adamh") and annealed.get("muonh")
    assert min(annealed["muonh"]) > _START


@pytest.mark.timeout(1800)
def test_lmca_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_lmca_anneal as t; t.check_lmca_updates()",
        device_count=2,
    )
