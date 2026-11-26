# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node tr0 (t0407): the prescribed logit-temperature path (optimizer ``logit_treplay``, fast_track/logit_treplay.py).

- six recipe train steps (nonsi + tl-d) on two CPU devices: an all-zero ``open`` path is the control exactly (every
  loss and every shared leaf bitwise, s stays 0); a nonzero ``open`` path puts s on path[t] at every step with step 0
  still the control's loss; ``track`` holds exp(s) |W_head| |g| on exp(path[t]) at every step;
- the path builder (tr0.build_path) interpolates the logged E ratio, is 0 at step 0, refuses sparse sources;
- the variants are nonsi-tld plus the s flags only; load_path refuses wrong modes and lengths.
"""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

STEPS = 6
BUILD = 100


def _fast_track_test(name):
    import importlib
    import sys

    here = Path(__file__).resolve().parents[1] / "grug" / "fast_track"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return importlib.import_module(f"experiments.grug.fast_track.{name}")


def check_treplay_train_steps() -> None:
    import tempfile

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jmp
    from jax.sharding import AxisType, Mesh
    from levanter.data.text.examples import GrugLmExample
    from levanter.grug.attention import AttentionMask

    from experiments.grug.fast_track.train import _make_train_step, initial_state

    r = _fast_track_test("test_radial_muonh")
    settings = {"radial_muonh": "nonsi", "head_anneal_power": 2.0, "matrix_anneal_power": 2.0,
                "matrix_anneal_continuous": True, "matrix_anneal_start": 79, "radial_r0_mult": 2.8284271247461903}  # fmt: skip
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    tmp = Path(tempfile.mkdtemp())

    def write(mode, path):
        f = tmp / f"{mode}-{len(list(tmp.iterdir()))}.json"
        f.write_text(json.dumps({"mode": mode, "steps": BUILD, "ln_path": [float(x) for x in path]}))
        return str(f)

    def run(mode=None, path=None):
        flag = mode is not None
        cfg = dataclasses.replace(r._config(dense=True), learned_logit_temp=flag)
        extra = {"learned_logit_temp": True, "logit_treplay": mode, "logit_treplay_path": write(mode, path)} if flag else {}
        optimizer = r._optimizer(**settings, **extra)
        tx = optimizer.build(BUILD)
        step = _make_train_step(tx, mp, z_loss_weight=1e-4)
        tokens = jax.random.randint(jax.random.key(1), (r._BATCH, r._SEQ), 0, cfg.vocab_size)
        seg = jnp.asarray(np.repeat([0, 1], [r._SEQ // 2 - 5, r._SEQ // 2 + 5])[None].repeat(r._BATCH, 0), jnp.int32)
        losses, params = [], []
        with jax.set_mesh(mesh):
            batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones(tokens.shape, jnp.float32),
                                  attn_mask=AttentionMask(is_causal=True, segment_ids=(seg, seg)))  # fmt: skip
            state = initial_state(cfg, optimizer=tx, mp=mp, key=jax.random.key(0))
            params.append(jax.tree.map(np.asarray, eqx.filter(state.params, eqx.is_array)))
            for _ in range(STEPS):
                state, metrics, _ = step(state, batch)
                losses.append(float(metrics["train/loss"]))
                params.append(jax.tree.map(np.asarray, eqx.filter(state.params, eqx.is_array)))
        return losses, params

    def flat(p):
        return {jax.tree_util.keystr(k): x for k, x in jax.tree_util.tree_flatten_with_path(p)[0]}

    def e_scale(p):
        f = flat(p)
        return (math.exp(float(f[".logit_log_temp"])) * float(np.linalg.norm(f[".output_proj"].astype(np.float64)))
                * float(np.linalg.norm(f[".final_norm.weight"].astype(np.float64))))  # fmt: skip

    l_ctrl, p_ctrl = run()
    # (1) all-zero open path: the control exactly
    l_zero, p_zero = run("open", np.zeros(BUILD + 1))
    print(f"tr0 control losses {l_ctrl}\ntr0 zero-path losses {l_zero}")
    assert all(math.isfinite(x) for x in l_ctrl)
    assert l_zero == l_ctrl, (l_zero, l_ctrl)
    for k in range(STEPS + 1):
        fc, fz = flat(p_ctrl[k]), flat(p_zero[k])
        assert set(fz) - set(fc) == {".logit_log_temp"}
        assert float(fz[".logit_log_temp"]) == 0.0, (k, fz[".logit_log_temp"])
        for name, x in fc.items():
            np.testing.assert_array_equal(fz[name], x, err_msg=f"zero path step {k} {name}")
    print("tr0: zero open path bitwise the control over every step and leaf")
    # (2) open path: s_t = path[t]
    path = np.concatenate([[0.0], 0.1 + 0.05 * np.arange(1, BUILD + 1)])
    l_open, p_open = run("open", path)
    assert l_open[0] == l_ctrl[0], (l_open[0], l_ctrl[0])
    s_open = [float(flat(p)[".logit_log_temp"]) for p in p_open]
    print(f"tr0 open s by step {s_open}; losses {l_open}")
    for k in range(STEPS + 1):
        assert s_open[k] == pytest.approx(path[k], abs=1e-6), (k, s_open[k], path[k])
    assert l_open[1] != l_ctrl[1]
    # (3) track: exp(s) |W| |g| = exp(path[t]) from step 1 on
    e0 = e_scale(p_ctrl[0])
    tpath = math.log(e0) + 0.3 + 0.02 * np.arange(BUILD + 1)
    l_trk, p_trk = run("track", tpath)
    es = [e_scale(p) for p in p_trk]
    print(f"tr0 track E by step {es}; targets {[math.exp(tpath[k]) for k in range(STEPS + 1)]}; losses {l_trk}")
    assert es[0] == pytest.approx(e0, rel=1e-6)
    for k in range(1, STEPS + 1):
        assert es[k] == pytest.approx(math.exp(tpath[k]), rel=2e-5), (k, es[k], math.exp(tpath[k]))
    assert all(math.isfinite(x) for x in l_open + l_trk)


@pytest.mark.timeout(1800)
def test_treplay_train_steps():
    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_tr0 as t; t.check_treplay_train_steps()",
        device_count=2,
    )


def _entry(e_by_step, loss=3.0, steps=3030):
    head = {str(s): 10.0 for s in e_by_step}
    gain = {str(s): v / 10.0 for s, v in e_by_step.items()}
    return {"paloma_macro_loss": loss, "num_steps": steps, "logit_mult": 1.0,
            "lgs_series": {"lgs/head_norm": head, "lgs/final_norm_gain": gain}}  # fmt: skip


def test_build_path(monkeypatch, tmp_path):
    from experiments.belay_loop import speedrun_arm as sa
    from experiments.belay_loop import tr0
    from experiments.grug.fast_track.logit_treplay import load_path

    steps = 3030
    reads = list(range(0, steps, 10))
    ctrl = {s: 1429.0 * (1 + s / 1000) for s in reads}
    bar = {s: 1429.0 * (1 + s / 400) for s in reads}
    store = {}
    tags = tr0.source_tags(4)
    assert tags == {"control": "d512-nonsi-tld-m1-r1-i2.82843-clglog-s4-n3030",
                    "bar": "d512-muonc-tld-m1-w0.2-a0.05-x2.83-clglog-s4-n3030"}  # fmt: skip
    entries = {f"{tr0.SOURCE}/{tags['control']}.json": _entry(ctrl), f"{tr0.SOURCE}/{tags['bar']}.json": _entry(bar)}
    monkeypatch.setattr(sa, "read_json", lambda url: entries.get(url) or store.get(url))
    monkeypatch.setattr(sa, "write_json", lambda url, value: store.__setitem__(url, value))
    url = str(tmp_path / "open.json")
    info = tr0.build_path("open", "d512", 4, steps, url)
    Path(url).write_text(json.dumps(store[url]))
    path = load_path(url, steps, "open")
    assert path[0] == 0.0 and path.shape == (steps + 1,)
    assert path[1000] == pytest.approx(math.log((1 + 1000 / 400) / (1 + 1000 / 1000)), rel=1e-6)
    assert path[1005] == pytest.approx(0.5 * (path[1000] + path[1010]), rel=1e-6)
    assert path[steps] == pytest.approx(path[3020])
    assert info["ln_path_at_0.6"] == pytest.approx(float(path[1818]), rel=1e-6)
    turl = str(tmp_path / "track.json")
    tr0.build_path("track", "d512", 4, steps, turl)
    Path(turl).write_text(json.dumps(store[turl]))
    tpath = load_path(turl, steps, "track")
    assert tpath[2000] == pytest.approx(math.log(bar[2000]), rel=1e-6)
    with pytest.raises(ValueError):
        load_path(turl, steps, "open")
    with pytest.raises(ValueError):
        load_path(url, steps - 1, "open")
    # a source with a gap is refused
    entries[f"{tr0.SOURCE}/{tags['bar']}.json"] = _entry({s: v for s, v in bar.items() if not 1000 < s < 1500})
    with pytest.raises(RuntimeError):
        tr0.build_path("open", "d512", 4, steps, url)
    # per-run report: the realized E against the bar
    entries[f"{tr0.SOURCE}/{tags['bar']}.json"] = _entry(bar)
    mine = _entry({s: v * 0.5 for s, v in bar.items()})
    mine.update(seed=4, rung="d512", train_loss_by_step={str(s): 2.0 for s in range(steps)})
    m, st = tr0.run_report(mine)
    assert m["tr0_ln_e_minus_bar_mean_pre"] == pytest.approx(math.log(0.5))
    assert m["tr0_train_loss_mean50_pre"] == 2.0 and st["effective_logit_scale_vs_bar_pre"] == pytest.approx(math.log(0.5))


def test_variants_and_tags():
    from experiments.belay_loop import speedrun_arm as sa
    from experiments.belay_loop import tr0

    for v, mode in (("nonsi-tld-trp", "open"), ("nonsi-tld-trk", "track")):
        opt, model_sets = sa.VARIANTS[v]
        assert opt == (*sa.VARIANTS["nonsi-tld"][0], "learned_logit_temp=true", f"logit_treplay={mode}")
        assert model_sets == ("learned_logit_temp=true",)
        assert v in sa.NONSI_TLD_VARIANTS
    tags = tr0.cell_tags((4,))
    assert tags["control"][4] == "d512-nonsi-tld-m1-r1-i2.82843-s4-n3030"
    assert tags["trp"][4] == "d512-nonsi-tld-trp-m1-r1-i2.82843-s4-n3030"
    assert tags["bar"][4] == "d512-muonc-tld-m1-w0.2-a0.05-x2.83-s4-n3030"


def test_fraction():
    from experiments.belay_loop import tr0

    f = tr0.fraction({3: 0.004, 4: 0.002}, {3: 0.006, 4: 0.006})
    assert f["value"] == pytest.approx(0.5) and f["n"] == 2 and f["se"] > 0


def test_optimizer_validation():
    r = _fast_track_test("test_radial_muonh")
    with pytest.raises(ValueError):
        r._optimizer(radial_muonh="nonsi", logit_treplay="open", logit_treplay_path="x.json")  # no learned_logit_temp
    with pytest.raises(ValueError):
        r._optimizer(radial_muonh="nonsi", learned_logit_temp=True, logit_treplay="sideways", logit_treplay_path="x")
    with pytest.raises(ValueError):
        r._optimizer(radial_muonh="nonsi", logit_treplay_path="x.json")
