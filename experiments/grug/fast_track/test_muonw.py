# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The MuonW flag of ``GrugMoeMuonHConfig`` (belay-wn node lad): off leaves the recipe's MuonH unchanged; on, every
group's one-step update equals the KMA MuonW equations; and the recipe's own train step runs with it."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
from experiments.grug.fast_track.optimizer import (
    ATTN_RES_QUERY_LR_SCALE,
    KDA_BETA_LR_MULT,
    logical_matrix_decay_mask,
)
from experiments.grug.fast_track.test_radial_muonh import (  # noqa: F401 (fixture)
    _BATCH,
    _SEQ,
    _config,
    _dotted,
    _model,
    _optimizer,
    mesh,
)

_MUONW = dict(muonw=True, muonw_lr_mult=1.41, muonw_matrix_weight_decay=0.1, muonw_aux_weight_decay=0.05)


def test_flag_off_is_the_recipe_and_validation():
    off = _optimizer()
    assert off.muonw is False
    with pytest.raises(ValueError):
        _optimizer(muonw=True, radial_muonh="softcap", radial_muonh_cap=2.0)
    with pytest.raises(ValueError):
        _optimizer(muonw=True, muonw_lr_mult=0.0)


def _leaves(tree):
    return {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def check_muonw_one_step() -> None:
    """After a warmup that ends at step 1, step 1 of each group equals the KMA MuonW update for its group:
    matrices -lr_m (O + wd_m W) with no sphere projection, head/Adam AdamW at the recipe LR with decay wd_a on logical
    matrices only. Run like the recipe train-step checks: two CPU devices, dense MLPs, jitted on the mesh (r0876/r0937:
    the MoE expert stacks on a size-1 mesh hit an ambiguous sharded Newton-Schulz contraction; the experts'
    distributed Newton-Schulz needs a GPU kernel)."""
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
    cfg = _optimizer(**_MUONW)
    cfg = dataclasses.replace(cfg, warmup=1, muonh_decay_power=0.7, lr_schedule="cosine")
    total = 100
    tx = cfg.build(total)
    labels = _leaves(cfg.create_mask(params))
    with jax.set_mesh(mesh):
        # Gradients with the parameters' own shardings, varied per entry.
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        state = jax.jit(tx.init)(params)
        zero = jax.jit(lambda ps: jax.tree.map(jnp.zeros_like, ps))(params)
        _, state = jax.jit(tx.update)(zero, state, params)  # step 0 (warmup LR 0); moments stay 0 for zero grads
        updates, state = jax.jit(tx.update)(grads, state, params)
        hyper = state.hyperparams
        lr, adam_lr = float(hyper["learning_rate"]), float(hyper["adam_lr"])
        assert lr > 0 and adam_lr > 0
        # Muon direction after two momentum steps (the first with zero gradient).
        direction = _grug_scale_with_muon(
            momentum=cfg.momentum, nesterov=cfg.nesterov, steps=cfg.backend_steps, muon_eps=cfg.muon_epsilon,
            coefficient_type=cfg.coefficient_type, pre_norm=cfg.muon_pre_norm,
        )  # fmt: skip
        dstate = jax.jit(direction.init)(params)
        _, dstate = jax.jit(direction.update)(zero, dstate, params)
        o, _ = jax.jit(direction.update)(grads, dstate, params)
    decay = _leaves(logical_matrix_decay_mask(params))
    p_l, g_l, u_l, o_l = _leaves(params), _leaves(grads), _leaves(updates), _leaves(o)
    # AdamW step 2 with a zero first gradient: m = 0.1 g (b1 0.9), v = (1-b2) g^2; bias corrections at count 2.
    b1, b2, eps = cfg.beta1, cfg.beta2, cfg.epsilon
    seen = set()
    for name, label in labels.items():
        p, g, u = np.asarray(p_l[name]), np.asarray(g_l[name]), np.asarray(u_l[name])
        if label in ("muonh", "kda_beta"):
            lr_m = lr * cfg.muonw_lr_mult * (KDA_BETA_LR_MULT if label == "kda_beta" else 1.0)
            expect = -lr_m * (np.asarray(o_l[name]) + cfg.muonw_matrix_weight_decay * p)
            np.testing.assert_allclose(u, expect, rtol=2e-4, atol=1e-7, err_msg=name)
        else:
            group_lr = {"adamh": lr, "attn_res_query": adam_lr * ATTN_RES_QUERY_LR_SCALE}.get(label, adam_lr)
            if label == "router":
                group_lr = adam_lr * cfg.router_lr_mult
            m_hat = (1 - b1) * g / (1 - b1**2)
            v_hat = (1 - b2) * g * g / (1 - b2**2)
            wd = cfg.muonw_aux_weight_decay if decay[name] else 0.0
            expect = -group_lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p)
            np.testing.assert_allclose(u, expect, rtol=2e-3, atol=1e-8, err_msg=f"{name} ({label})")
        seen.add(label)
    print("MuonW groups checked:", sorted(seen))
    assert {"muonh", "adamh", "adam"} <= seen
    # Decay is on logical matrices only (KMA's mask): the token embedding decays; vectors, including stacked per-layer
    # norm gains, do not. Stacked ``.weight`` leaves of logical rank 2 (the SConv kernels) do decay, as in KMA's MuonW
    # (r0981: the earlier assertion that no stacked ``.weight`` decays was wrong about that mask, not the port).
    shapes = {n: np.shape(x) for n, x in p_l.items()}
    aux = {n: lab for n, lab in labels.items() if lab not in ("muonh", "kda_beta")}
    decayed = sorted(n for n in aux if decay[n])
    print("MuonW AdamW-decayed leaves:", [(n, shapes[n]) for n in decayed])
    assert any("token_embed" in n for n in decayed)
    for n in aux:
        logical_rank = len(shapes[n]) - int(".stacked." in _dotted(n))
        assert decay[n] == (logical_rank >= 2), (n, shapes[n], decay[n])
    assert any(not decay[n] for n in aux if n.endswith(".weight")), "no undecayed norm gain found"


def check_muonw_train_steps() -> None:
    """Four steps of the recipe's own train step with MuonW on (two CPU devices, dense MLPs, as the radial check):
    loss finite and falling is not required, but finite; MuonW matrices leave their sphere (norm changes)."""
    import jmp
    from jax.sharding import AxisType, Mesh
    from levanter.data.text.examples import GrugLmExample
    from levanter.grug.attention import AttentionMask

    from experiments.grug.fast_track.train import _make_train_step, initial_state

    dev_mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    cfg = _config(dense=True)
    optimizer = _optimizer(**_MUONW)
    tx = optimizer.build(100)
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    step = _make_train_step(tx, mp, z_loss_weight=1e-4)
    tokens = jax.random.randint(jax.random.key(1), (_BATCH, _SEQ), 0, cfg.vocab_size)
    segment_ids = jnp.asarray(np.repeat([0, 1], [_SEQ // 2 - 5, _SEQ // 2 + 5])[None].repeat(_BATCH, 0), jnp.int32)
    with jax.set_mesh(dev_mesh):
        batch = GrugLmExample(
            tokens=tokens,
            loss_weight=jnp.ones(tokens.shape, jnp.float32),
            attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
        )
        state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
        before = eqx.filter(state.params, eqx.is_array)
        labels = jax.tree_util.tree_leaves(optimizer.create_mask(before))
        before = [np.asarray(x) for x in jax.tree_util.tree_leaves(before)]
        losses = []
        for _ in range(4):
            state, metrics, _ = step(state, batch)
            losses.append(float(metrics["train/loss"]))
    assert all(np.isfinite(losses)), losses
    after = [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(state.params, eqx.is_array))]
    changed = [
        abs(np.linalg.norm(a) / np.linalg.norm(b) - 1)
        for a, b, label in zip(after, before, labels, strict=True)
        if label == "muonh" and np.linalg.norm(b) > 0
    ]
    print(f"muonw train steps: losses {losses}; matrix norm changes max {max(changed):.2e}")
    assert all(np.isfinite(a).all() for a in after)
    assert max(changed) > 1e-5, changed


@pytest.mark.timeout(1800)
def test_one_step_matches_the_kma_equations():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_muonw as t; t.check_muonw_one_step()",
        device_count=2,
    )


@pytest.mark.timeout(1800)
def test_recipe_train_steps_with_muonw():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_muonw as t; t.check_muonw_train_steps()",
        device_count=2,
    )


_MUONC = dict(_MUONW, muonc=True)


def check_muonc_steps() -> None:
    """MuonC (belay-wn nodes mcd/lad4): over a whole short schedule (warmup, then the recipe's cosine with decay power
    0.7 down to ``min_lr_ratio``), with the same parameters and gradients every step, MuonC's update equals MuonW's
    except on the Muon matrices, where ``u_C - u_W = lr_m * lambda * (1 - lr_t / lr_max) * W``
    (MuonW ``-lr_m (O + lambda W)``, MuonC ``-lr_m (O + lambda lr_t/lr_max W)``). The head and every Adam group are
    MuonW's (to float32 rounding). Two CPU devices, dense MLPs, jitted on the mesh, as ``check_muonw_one_step``."""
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
    configs = {
        name: dataclasses.replace(_optimizer(**kw), warmup=2, muonh_decay_power=0.7, lr_schedule="cosine")
        for name, kw in (("w", _MUONW), ("c", _MUONC))
    }
    assert configs["c"].muonc and not configs["w"].muonc
    with pytest.raises(ValueError):
        _optimizer(muonc=True)  # MuonC needs muonw
    labels = _leaves(configs["w"].create_mask(params))
    assert labels == _leaves(configs["c"].create_mask(params))
    p_l = _leaves(params)
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {name: cfg.build(total) for name, cfg in configs.items()}
        states = {name: jax.jit(tx.init)(params) for name, tx in txs.items()}
        steps = {name: jax.jit(tx.update) for name, tx in txs.items()}
        cfg = configs["c"]
        ratios, max_gap = [], 0.0
        for k in range(total):
            out = {}
            for name in ("w", "c"):
                upd, states[name] = steps[name](grads, states[name], params)
                out[name] = (_leaves(upd), float(states[name].hyperparams["learning_rate"]))
            (u_w, lr_w), (u_c, lr_c) = out["w"], out["c"]
            assert lr_w == lr_c, (k, lr_w, lr_c)
            ratio = lr_c / cfg.learning_rate
            ratios.append(ratio)
            for name, label in labels.items():
                uw, uc, p = np.asarray(u_w[name]), np.asarray(u_c[name]), np.asarray(p_l[name])
                if label in ("muonh", "kda_beta"):
                    lr_m = lr_c * cfg.muonw_lr_mult * (KDA_BETA_LR_MULT if label == "kda_beta" else 1.0)
                    expect = uw + lr_m * cfg.muonw_matrix_weight_decay * (1.0 - ratio) * p
                    np.testing.assert_allclose(uc, expect, rtol=1e-4, atol=1e-9, err_msg=f"step {k} {name}")
                    max_gap = max(max_gap, float(np.abs(uc - uw).max()))
                else:
                    # Same AdamW on the same inputs (separately jitted programs, so allow float32 rounding).
                    np.testing.assert_allclose(uc, uw, rtol=1e-6, atol=1e-12, err_msg=f"step {k} {name} ({label})")
    print(f"MuonC steps checked: lr_t/lr_max over the schedule {[round(r, 4) for r in ratios]}; max |u_C - u_W| "
          f"on matrices {max_gap:.3e}; groups {sorted(set(labels.values()))}")
    # The schedule moved through warmup, the peak and the decay: MuonC differs from MuonW where lr_t < lr_max.
    assert max(ratios) == pytest.approx(1.0, abs=1e-6) and min(ratios[3:]) < 0.5, ratios
    assert max_gap > 0


@pytest.mark.timeout(1800)
def test_muonc_matches_muonw_with_scheduled_matrix_decay():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_muonw as t; t.check_muonc_steps()",
        device_count=2,
    )


_MUONW_LAD4 = dict(muonw=True, muonw_lr_mult=1.0, muonw_matrix_weight_decay=0.05, muonw_aux_weight_decay=0.05)
_HEAD_MULT = 0.35


def check_muonw_head_lr_mult() -> None:
    """Node lwh: MuonW with ``muonw_head_lr_mult`` (lad4's point 1x / 0.05 / 0.05, head x0.35). Over a whole short
    schedule (warmup, then the recipe's cosine with decay power 0.7), with the same parameters and gradients every
    step: on the ``adamh`` head the update is 0.35 x default MuonW's (AdamW's step -lr (m/(sqrt v + eps) + wd W) is
    linear in lr); every other leaf's update is bitwise default MuonW's. ``muonw_head_lr_mult=1.0`` given explicitly
    builds the same config as leaving it out. Two CPU devices, dense MLPs, jitted on the mesh, as the other checks."""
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
        "w": dataclasses.replace(_optimizer(**_MUONW_LAD4), **sched),
        "h": dataclasses.replace(_optimizer(**_MUONW_LAD4, muonw_head_lr_mult=_HEAD_MULT), **sched),
    }
    assert dataclasses.replace(_optimizer(**_MUONW_LAD4, muonw_head_lr_mult=1.0), **sched) == configs["w"]
    diff = {f.name for f in dataclasses.fields(configs["w"])
            if getattr(configs["w"], f.name) != getattr(configs["h"], f.name)}  # fmt: skip
    assert diff == {"muonw_head_lr_mult"}, diff
    with pytest.raises(ValueError):
        _optimizer(muonw_head_lr_mult=0.35)  # needs muonw
    with pytest.raises(ValueError):
        _optimizer(**_MUONW_LAD4, muonw_head_lr_mult=0.0)
    labels = _leaves(configs["w"].create_mask(params))
    assert labels == _leaves(configs["h"].create_mask(params))
    assert "adamh" in set(labels.values()), sorted(set(labels.values()))
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        txs = {name: cfg.build(total) for name, cfg in configs.items()}
        states = {name: jax.jit(tx.init)(params) for name, tx in txs.items()}
        steps = {name: jax.jit(tx.update) for name, tx in txs.items()}
        worst_ratio_err, head_leaves, other_leaves, head_nonzero = 0.0, set(), set(), 0
        for k in range(total):
            out = {}
            for name in ("w", "h"):
                upd, states[name] = steps[name](grads, states[name], params)
                out[name] = (_leaves(upd), float(states[name].hyperparams["learning_rate"]))
            (u_w, lr_w), (u_h, lr_h) = out["w"], out["h"]
            assert lr_w == lr_h, (k, lr_w, lr_h)
            for name, label in labels.items():
                uw, uh = np.asarray(u_w[name]), np.asarray(u_h[name])
                if label == "adamh":
                    np.testing.assert_allclose(uh, _HEAD_MULT * uw, rtol=1e-5, atol=1e-12, err_msg=f"step {k} {name}")
                    nz = np.abs(uw) > 1e-20
                    if nz.any():
                        head_nonzero += 1
                        worst_ratio_err = max(worst_ratio_err, float(np.abs(uh[nz] / uw[nz] - _HEAD_MULT).max()))
                    head_leaves.add(name)
                else:
                    np.testing.assert_array_equal(uh, uw, err_msg=f"step {k} {name} ({label}) not bitwise default")
                    other_leaves.add(name)
    print(f"MuonW head LR mult checked: head x{_HEAD_MULT} on {sorted(head_leaves)} over {total} steps "
          f"(max |ratio - {_HEAD_MULT}| {worst_ratio_err:.2e}, {head_nonzero} nonzero head steps); "
          f"{len(other_leaves)} other leaves bitwise default MuonW; groups {sorted(set(labels.values()))}")
    assert head_leaves and other_leaves and head_nonzero > 0


@pytest.mark.timeout(1800)
def test_muonw_head_lr_mult_scales_the_head_alone():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_muonw as t; t.check_muonw_head_lr_mult()",
        device_count=2,
    )
