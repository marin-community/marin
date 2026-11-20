# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lgt (t0098): the learned head log-temperature s (model and optimizer ``learned_logit_temp``).

- at s = 0 the model is the flag-off model exactly (same weights, same loss, bitwise);
- s receives a gradient, it matches a finite difference, and s = log c gives the fixed ``logit_mult = c`` model;
- the optimizer routes s (and only s) to the ``logit_temp`` group, every other leaf keeps its flag-off label;
- four recipe train steps on two CPU devices, for both carriers (nonsi + tl-d, MuonC + tl-d): step-0 loss equals the
  flag-off run's bitwise, s moves off 0, Adam's step on s is bounded by the head LR summed over the steps, and every
  other leaf's first nonzero-LR update equals the flag-off run's at step 1 (nothing else moves at the first step).
"""

import dataclasses
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

C = 2.2043346366086247


def _fast_track_test(name):
    import importlib
    import sys

    here = Path(__file__).resolve().parents[1] / "grug" / "fast_track"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return importlib.import_module(f"experiments.grug.fast_track.{name}")


def test_s0_is_the_flag_off_model_exactly():
    t = _fast_track_test("test_kda_local")
    mesh, off = t._model()
    _, on = t._model(learned_logit_temp=True)
    assert on.logit_log_temp is not None and float(on.logit_log_temp) == 0.0 and off.logit_log_temp is None
    # every shared leaf identical: the new leaf consumes no init key
    flat_off = jax.tree_util.tree_flatten_with_path(eqx.filter(off, eqx.is_array))[0]
    flat_on = dict((jax.tree_util.keystr(p), x) for p, x in jax.tree_util.tree_flatten_with_path(eqx.filter(on, eqx.is_array))[0])
    for path, x in flat_off:
        np.testing.assert_array_equal(np.asarray(x), np.asarray(flat_on[jax.tree_util.keystr(path)]))
    assert set(flat_on) - {jax.tree_util.keystr(p) for p, _ in flat_off} == {".logit_log_temp"}
    tokens = jax.random.randint(jax.random.PRNGKey(3), (2, t._SEQ), 0, t._VOCAB)
    weights = jnp.ones(tokens.shape)
    with jax.set_mesh(mesh):
        a = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights))(off)
        b, metrics = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights, return_router_metrics=True))(on)
    assert float(a) == float(b)
    assert float(metrics["train/aux/logit_log_temp"]) == 0.0


def test_s_gets_a_gradient_and_log_c_is_logit_mult_c():
    t = _fast_track_test("test_kda_local")
    mesh, on = t._model(learned_logit_temp=True)
    _, fixed = t._model(logit_mult=C)
    tokens = jax.random.randint(jax.random.PRNGKey(4), (2, t._SEQ), 0, t._VOCAB)
    weights = jnp.ones(tokens.shape)

    def at(s):
        return eqx.tree_at(lambda m: m.logit_log_temp, on, jnp.asarray(s, jnp.float32))

    with jax.set_mesh(mesh):
        loss = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights))
        grad = eqx.filter_jit(eqx.filter_grad(lambda m: m.next_token_loss(tokens, weights)))
        g0 = float(grad(on).logit_log_temp)
        h = 1e-2
        fd = (float(loss(at(h))) - float(loss(at(-h)))) / (2 * h)
        l_logc, l_fixed = float(loss(at(math.log(C)))), float(loss(fixed))
        g_logc = float(grad(at(math.log(C))).logit_log_temp)
    assert math.isfinite(g0) and abs(g0) > 1e-6, g0
    assert g0 == pytest.approx(fd, rel=2e-2, abs=1e-5)
    assert l_logc == pytest.approx(l_fixed, rel=1e-5, abs=1e-5)
    assert math.isfinite(g_logc)


def test_optimizer_routes_only_s():
    r = _fast_track_test("test_radial_muonh")
    mesh = r.Mesh(np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
                  ("replica_dcn", "data", "expert", "model"), axis_types=(r.AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        off_params = eqx.filter(r.Transformer.init(r._config(), key=jax.random.key(0)), eqx.is_array)
        on_params = eqx.filter(r.Transformer.init(dataclasses.replace(r._config(), learned_logit_temp=True),
                                                  key=jax.random.key(0)), eqx.is_array)  # fmt: skip
    for settings in ({"radial_muonh": "nonsi"}, {"muonw": True, "muonc": True}):
        off = r._optimizer(**settings)
        on = r._optimizer(**settings, learned_logit_temp=True)
        lab_off, lab_on = r._labels(off, off_params), r._labels(on, on_params)
        assert lab_on.pop(".logit_log_temp") == "logit_temp", settings
        assert lab_on == lab_off, settings
        assert "logit_temp" not in set(lab_off.values())


def check_lgt_train_steps(carrier: str) -> None:
    """Child process with two CPU devices (as ``test_radial_muonh.check_radial_train_steps``): four recipe train steps
    with the flag on and off, same init key and batch."""
    import jmp
    from jax.sharding import AxisType, Mesh
    from levanter.data.text.examples import GrugLmExample
    from levanter.grug.attention import AttentionMask

    from experiments.grug.fast_track.optimizer import power_anneal_schedule
    from experiments.grug.fast_track.train import _make_train_step, initial_state

    r = _fast_track_test("test_radial_muonh")
    anneal = {"head_anneal_power": 2.0, "matrix_anneal_power": 2.0, "matrix_anneal_continuous": True,
              "matrix_anneal_start": 79}  # fmt: skip
    settings = {"nonsi": {"radial_muonh": "nonsi", **anneal},
                "muonc": {"muonw": True, "muonc": True, "muonw_matrix_weight_decay": 0.2,
                          "muonw_aux_weight_decay": 0.05, **anneal}}[carrier]  # fmt: skip
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    runs = {}
    for flag in (False, True):
        cfg = dataclasses.replace(r._config(dense=True), learned_logit_temp=flag)
        optimizer = r._optimizer(**settings, learned_logit_temp=flag)
        tx = optimizer.build(100)
        step = _make_train_step(tx, mp, z_loss_weight=1e-4)
        tokens = jax.random.randint(jax.random.key(1), (r._BATCH, r._SEQ), 0, cfg.vocab_size)
        seg = jnp.asarray(np.repeat([0, 1], [r._SEQ // 2 - 5, r._SEQ // 2 + 5])[None].repeat(r._BATCH, 0), jnp.int32)
        losses, temps, params = [], [], []
        with jax.set_mesh(mesh):
            batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones(tokens.shape, jnp.float32),
                                  attn_mask=AttentionMask(is_causal=True, segment_ids=(seg, seg)))  # fmt: skip
            state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
            params.append(jax.tree.map(np.asarray, eqx.filter(state.params, eqx.is_array)))
            for _ in range(4):  # step 0 runs at the warmup LR of 0
                state, metrics, _ = step(state, batch)
                losses.append(float(metrics["train/loss"]))
                if flag:
                    temps.append(float(state.params.logit_log_temp))
                params.append(jax.tree.map(np.asarray, eqx.filter(state.params, eqx.is_array)))
        runs[flag] = (losses, temps, params, optimizer)
    (l_off, _, p_off, opt), (l_on, temps, p_on, _) = runs[False], runs[True]
    print(f"lgt {carrier}: losses off {l_off} on {l_on}; s by step {temps}")
    assert all(math.isfinite(x) for x in l_off + l_on)
    assert l_on[0] == l_off[0], (l_on[0], l_off[0])  # s = 0: the same model at step 0, bitwise
    assert abs(temps[-1]) > 0, temps  # s received a gradient and moved
    head = power_anneal_schedule(opt.muonh_schedule(100), float(opt.learning_rate), opt.head_anneal_power)
    if opt.muonw and opt.muonw_head_lr_mult != 1.0:
        raise AssertionError("the test's MuonC cell is head x1")
    bound = sum(float(head(i)) for i in range(4))
    assert abs(temps[-1]) <= 1.05 * bound + 1e-7, (temps, bound)  # Adam: |step| <= lr per step
    # The first step that moves anything (LR 0 at step 0): every other leaf equals the flag-off run's, as s is still 0
    # in that step's forward (s enters the forward only after its own first nonzero update).
    k = next(i for i in range(1, 5) if temps[i - 1] != 0.0)
    flat_off = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(p_off[k])[0]}
    flat_on = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(p_on[k])[0]}
    assert set(flat_on) - set(flat_off) == {".logit_log_temp"}
    for name, x in flat_off.items():
        np.testing.assert_allclose(flat_on[name], x, rtol=0, atol=1e-6, err_msg=f"{carrier} step {k} {name}")
    print(f"lgt {carrier}: first moving step {k}: every other leaf equals flag-off; s {temps}; Adam bound {bound}")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("carrier", ["nonsi", "muonc"])
def test_lgt_train_steps(carrier):
    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        f"import test_lgt as t; t.check_lgt_train_steps({carrier!r})",
        device_count=2,
    )


def test_lgt_variants_and_scale_report():
    from experiments.belay_loop import lgs, speedrun_arm as sa

    for v, base in (("nonsi-tld-lgt", "nonsi-tld"), ("muonc-tld-lgt", "muonc-tld")):
        opt, model_sets = sa.VARIANTS[v]
        assert opt == (*sa.VARIANTS[base][0], "learned_logit_temp=true") and model_sets == ("learned_logit_temp=true",)
    rec = sa.Recorder()
    rec.record(None, {"params/norm/output_proj": 3.0, "params/norm/final_norm/weight": 2.0,
                      "train/aux/logit_log_temp": 0.5}, 10)  # fmt: skip
    rec.record(None, {"train/aux/logit_log_temp": 0.7}, 11)
    rec.record(None, {"params/norm/output_proj": 4.0, "params/norm/final_norm/weight": 2.0}, 20)
    assert rec.series["lgs/log_temp"] == {10: 0.5, 11: 0.7}
    summary = {"logit_mult": 1.0, "num_steps": 20,
               "lgs_series": {k: {str(s): v for s, v in rows.items()} for k, rows in rec.series.items()}}
    eff = lgs.eff_series(summary)
    assert eff[10] == pytest.approx(math.exp(0.5) * 6.0) and eff[20] == pytest.approx(math.exp(0.7) * 8.0)
    rep = lgs.scale_report(summary)
    assert rep["logit_log_temp_end"] == 0.7 and rep["logit_temp_end"] == pytest.approx(math.exp(0.7))
    # a run without s: E unchanged (lgd's read)
    del summary["lgs_series"]["lgs/log_temp"]
    assert lgs.eff_series(summary)[20] == pytest.approx(8.0)
