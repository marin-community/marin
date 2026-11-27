# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node scr CPU checks: every cell's label and built config at every rung (softcap + tl-d differs from nonsi + tl-d
only in the radius mode and bound; the hlw cells only in the model's logit_mult = hlw_law.training_c(rung); the
RADIAL_CAP cells only in radial_muonh_cap), the softcap barrier bitwise the unchanged rule at the new bounds, and the
read's aggregation on synthetic rows."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.belay_loop import hlw_law
from experiments.belay_loop import scr_read
from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track import belay_s7
from experiments.grug.fast_track.radial_muonh import radial_muonh

pytestmark = pytest.mark.timeout(1800)
R0 = scr_read.R0


def _cell(cell: str, rung: str, steps: int):
    variant = {"ctl": "nonsi-tld", "ctlh": f"nonsi-tld-hlw-{rung}", "sc": "tld"}.get(cell, f"softcap-tld-hlw-{rung}")
    label, extra = sa.ladder_label(variant, 1.0, 0.1, 0.05, steps, r0_mult=R0)
    if cell.startswith("sch-c"):
        cap = sa.radial_cap_from_env(variant, {"RADIAL_CAP": cell.removeprefix("sch-c")})
        extra += (f"radial_muonh_cap={cap!r}",)
        label += f"-c{cap:g}"
    return variant, label, extra


@pytest.mark.parametrize("rung", scr_read.RUNGS)
def test_cells_build(rung):
    steps = belay_s7.RUNGS[rung][1]
    built = {}
    for cell in scr_read.cells(rung):
        variant, label, extra = _cell(cell, rung, steps)
        assert label == scr_read.label(cell, rung), (cell, label)
        built[cell], _ = sa.build_config(variant, 440, steps, f"chk-{cell}", f"/tmp/chk-scr/{rung}/{cell}", rung, extra)
    c = hlw_law.training_c(rung)
    for cell, cfg in built.items():
        opt = cfg.optimizer
        assert cfg.trainer.trainer.num_train_steps == steps
        assert opt.radial_r0_mult == R0
        assert opt.matrix_anneal_start == sa.tld_start(steps)
        assert cfg.model.logit_mult == (1.0 if cell in ("ctl", "sc") else c)
        assert float(opt.radial_muonh_cap) == scr_read.want_cap(cell)
        assert opt.radial_muonh == ("nonsi" if cell.startswith("ctl") else "softcap")
    ctl, sc = built["ctl"], built["sc"]
    assert dataclasses.replace(sc.optimizer, radial_muonh="nonsi", radial_muonh_cap=0.0) == ctl.optimizer
    assert sc.model == ctl.model
    assert sc.trainer.trainer.train_batch_size == ctl.trainer.trainer.train_batch_size
    for hcell, base in (("ctlh", "ctl"), ("sch", "sc")):
        assert built[hcell].optimizer == built[base].optimizer
        assert dataclasses.replace(built[hcell].model, logit_mult=1.0) == built[base].model
    for cell in scr_read.cells(rung):
        if cell.startswith("sch-c"):
            assert dataclasses.replace(built[cell].optimizer, radial_muonh_cap=2.0) == built["sch"].optimizer
            assert built[cell].model == built["sch"].model


def test_cap_knob_refuses_nonsi_and_bad_values():
    with pytest.raises(ValueError):
        sa.radial_cap_from_env("nonsi-tld", {"RADIAL_CAP": "0.5"})
    with pytest.raises(ValueError):
        sa.radial_cap_from_env("tld", {"RADIAL_CAP": "0"})
    assert sa.radial_cap_from_env("tld", {}) is None


@pytest.mark.parametrize("cap", [2.0, 1.0, 0.5, 0.25])
def test_barrier_bitwise_softcap_rule(cap):
    """radial_muonh at bound c: the log-radius step is a (1 - (s/c)^2) outward and a inward, bitwise, and s stays
    inside (-c, c) over many steps with a constant outward push."""
    base = optax.GradientTransformation(lambda p: optax.EmptyState(), lambda g, s, p=None: (jax.tree.map(jnp.zeros_like, g), s))
    lr = 0.05
    tx = radial_muonh(base, learning_rate=lr, cap=cap)
    key = jax.random.PRNGKey(0)
    p = {"w": jax.random.normal(key, (8, 6), jnp.float32)}
    state = tx.init(p)
    s_hist = []
    for t in range(200):
        g = {"w": -p["w"] if t % 7 else p["w"] * 0.5}  # mostly outward (dL/ds < 0), sometimes inward
        upd, new = tx.update(g, state, p)
        s_old = state.s["w"]
        count = new.count.astype(jnp.float32)
        m, v = new.mu["w"], new.nu["w"]
        a = -lr * (m / (1 - 0.9**count)) / (jnp.sqrt(v / (1 - 0.99**count)) + 1e-30)
        ref = jnp.where(a * s_old > 0, a * (1.0 - jnp.square(s_old / cap)), a)
        np.testing.assert_array_equal(np.asarray(new.s["w"]), np.asarray(s_old + ref))
        p = jax.tree.map(lambda x, u: x + u, p, upd)
        state = new
        s_hist.append(float(new.s["w"].reshape(())))
    assert max(abs(x) for x in s_hist) < cap
    assert max(abs(x) for x in s_hist) > 0.5 * cap or cap >= 2.0


def test_read_aggregation():
    rows = {}
    for r in scr_read.RUNGS:
        steps = belay_s7.RUNGS[r][1]
        for c in scr_read.cells(r):
            base = {"ctl": 2.500, "ctlh": 2.499, "sc": 2.497, "sch": 2.496}.get(c, 2.495)
            cap = scr_read.want_cap(c)
            rows[(r, c)] = {"paloma_macro_loss": base, "hardware": "GB200", "last_step": steps,
                            "logit_mult": 1.0 if c in ("ctl", "sc") else hlw_law.training_c(r),
                            "optimizer": {"radial_muonh_cap": cap},
                            "hidden_series": {"paths": {"hidden/norm/attn": [[0, 1.0], [int(0.8 * steps), 1.1], [steps, 1.2]]}}}  # fmt: skip
    m, st, missing = scr_read.summarize(rows)
    assert not missing and m["logit_mult_ok"] == 1.0 and m["radial_cap_ok"] == 1.0
    assert abs(m["sc_minus_ctl_d1280"] + 0.003) < 1e-12
    assert m["softcap_beats_nonsi_every_rung"] == 1.0
    mean, sd = scr_read.posterior_one(-0.003)
    assert abs(m["sc_minus_ctl_d1280_post_mean"] - mean) < 1e-12 and mean < 0
    # The intercept prior shrinks a constant nonzero effect and can induce a slope.
    design = np.column_stack([np.ones(len(scr_read.RUNGS)),
                              [math.log2(scr_read.WIDTH[r] / 512) for r in scr_read.RUNGS]])
    precision = np.diag([scr_read.PRIOR_SD**-2, scr_read.SLOPE_SD**-2])
    expected = np.linalg.solve(
        design.T @ design / scr_read.PAIR_SD**2 + precision,
        design.T @ np.full(len(scr_read.RUNGS), -0.003) / scr_read.PAIR_SD**2,
    )
    np.testing.assert_allclose(
        [m["sc_minus_ctl_pooled_a_mean"], m["sc_minus_ctl_pooled_slope_per_log2_width_mean"]],
        expected, rtol=1e-12, atol=1e-12,
    )
    assert m["d512_best_cap"] in (1.0, 0.5, 0.25)
    assert abs(st["d512/sc/log_growth_u0.8_to_1/attn"] - math.log(1.2 / 1.1)) < 1e-12
