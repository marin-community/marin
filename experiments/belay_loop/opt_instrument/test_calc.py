"""Unit tests for the instrument numerics (numpy only, no W&B, no training)."""

import numpy as np

from experiments.belay_loop.opt_instrument.calc import (
    flag_jumps,
    growth_rates,
    paired_gap,
    ratio_at_fraction,
    stitch,
    refused_ranges,
    drop_ranges,
    trailing_median,
    window_mean,
)


def test_paired_gap_equal_steps_pairs_identical_steps():
    s = np.arange(0, 1000)
    ctl = 3.0 - s / 1000
    run = ctl - 0.01
    r = paired_gap(s, run, 1000, s, ctl, 1000, 0.8)
    assert r["align"] == "step"
    assert abs(r["gap"] + 0.01) < 1e-12
    assert r["n"] == 200
    assert r["span"][0] >= 0.8


def test_paired_gap_equal_steps_ignores_unpaired_steps():
    s = np.arange(0, 1000)
    ctl = np.full(1000, 2.0)
    run_s = s[::2]
    run = np.full(run_s.size, 2.5)
    r = paired_gap(run_s, run, 1000, s, ctl, 1000, 0.8)
    assert r["n"] == 100 and abs(r["gap"] - 0.5) < 1e-12


def test_paired_gap_equal_time_aligns_on_fraction():
    # control 1000 steps; run 800 steps with the same loss-vs-fraction curve minus 0.02
    cs = np.arange(1000)
    rs = np.arange(800)
    ctl = 3.0 - cs / 1000
    run = 3.0 - rs / 800 - 0.02
    r = paired_gap(rs, run, 800, cs, ctl, 1000, 0.8)
    assert r["align"] == "fraction"
    assert abs(r["gap"] + 0.02) < 1e-9
    # comparing by step index instead would be badly wrong; make sure we did not
    assert r["span"][1] <= 799 / 800 + 1e-12


def test_paired_gap_window_empty():
    s = np.arange(100)
    r = paired_gap(s, s * 0.0, 1000, s, s * 0.0, 1000, 0.8)
    assert r["gap"] is None and r["n"] == 0


def test_window_mean_and_trailing_median():
    s = np.arange(20, dtype=float)
    v = np.arange(20, dtype=float)
    m = window_mean(s, v, s - 10, s)
    assert m[15] == np.mean(np.arange(6, 16))
    t = trailing_median(s, v, 5)
    assert np.isnan(t[0]) and t[10] == np.median([5, 6, 7, 8, 9])


def _synthetic(spike_steps, loss_jump, grad_jump, n=3000, grad_every=1):
    s = np.arange(n)
    loss = 2.0 + 0.002 * np.sin(s)
    grad = 0.15 + 0.01 * np.cos(s)
    for k in spike_steps:
        loss[k:k + 10] += loss_jump
        grad[k:k + 3] *= grad_jump
    gs = s[::grad_every]
    return s, loss, gs, grad[::grad_every]


def test_flag_jumps_both_conditions():
    s, loss, gs, g = _synthetic([1000, 2000], 0.08, 30.0)
    out = flag_jumps(s, loss, gs, g)
    assert len(out["flagged"]) == 2
    assert {e["step"] // 100 for e in out["flagged"]} == {10, 20}
    assert all(e["loss_excess"] > 0.02 and e["grad_ratio"] > 10 for e in out["flagged"])


def test_flag_jumps_loss_only_and_grad_only_are_not_flagged():
    s, loss, gs, g = _synthetic([1000], 0.08, 2.0)
    out = flag_jumps(s, loss, gs, g)
    assert out["flagged"] == [] and len(out["loss_only"]) == 1
    s, loss, gs, g = _synthetic([1000], 0.005, 30.0)
    out = flag_jumps(s, loss, gs, g)
    assert out["flagged"] == [] and len(out["grad_only"]) == 1


def test_flag_jumps_skips_warmup_region():
    s, loss, gs, g = _synthetic([100], 0.08, 30.0)
    assert flag_jumps(s, loss, gs, g)["flagged"] == []


def test_growth_rates_and_acceleration_shape():
    f = np.linspace(0, 1, 101)
    n = np.exp(np.where(f < 0.75, 0.1 * f, 0.075 + 1.0 * (f - 0.75)))
    r = growth_rates(f, n)
    assert abs(r[0] - 0.1) < 1e-6 and abs(r[3] - 1.0) < 1e-6


def test_ratio_at_fraction():
    f1 = np.linspace(0, 1, 1001)
    f2 = np.linspace(0, 1, 501)
    r = ratio_at_fraction(f1, np.full_like(f1, 0.3), f2, np.full_like(f2, 0.15), [0.5, 0.9])
    assert r == [2.0, 2.0]


def test_stitch_restart_from_scratch_drops_abandoned_later_steps():
    # attempt 1 reached step 30, attempt 2 restarted from 0 and is at step 10: steps 20/30 of attempt 1 must go
    old = {0: {"l": 9.0}, 10: {"l": 3.0}, 20: {"l": 2.8}, 30: {"l": 2.7}}
    new = {0: {"l": 9.1}, 10: {"l": 3.1}}
    assert stitch([old, new], [0, 0]) == {0: {"l": 9.1}, 10: {"l": 3.1}}


def test_stitch_resume_from_checkpoint_keeps_earlier_steps():
    # attempt 1 logged to step 30, checkpoint at 20; attempt 2 resumes at 20
    old = {0: {"l": 9.0}, 10: {"l": 3.0}, 20: {"l": 2.8}, 30: {"l": 2.7}}
    new = {20: {"l": 2.81}, 40: {"l": 2.6}}
    assert stitch([old, new], [0, 20]) == {0: {"l": 9.0}, 10: {"l": 3.0}, 20: {"l": 2.81}, 40: {"l": 2.6}}


def test_stitch_start_is_the_first_train_step_not_the_first_row_of_the_key():
    # an eval key first logged at 25 by the new run: the run's start (its first train step, 0) still decides
    old = {10: {"p": 4.0}, 30: {"p": 3.5}}
    new = {25: {"p": 3.9}}
    assert stitch([old, new], [None, 0]) == {25: {"p": 3.9}}
    # a run with no train steps (eval-only resume): falls back to its first row
    assert stitch([old, {30: {"p": 3.4}}], [10, None]) == {10: {"p": 4.0}, 30: {"p": 3.4}}


def test_stitch_skips_empty_runs():
    assert stitch([{}, {5: {"l": 1.0}}, {}], [None, 5, None]) == {5: {"l": 1.0}}


def test_paired_gap_standard_error_when_batches_differ():
    rng = np.random.default_rng(0)
    steps = np.arange(1000)
    ctl = 3.0 + rng.normal(0, 0.1, 1000)
    same = paired_gap(steps, ctl - 0.01, 1000, steps, ctl, 1000, 0.0)
    assert same["align"] == "step" and same["se"] is None
    rsteps = np.arange(900)
    run = 3.0 - 0.01 + rng.normal(0, 0.1, 900)  # independent batches: per-point sd ~0.14, se ~0.14/sqrt(n)
    fr = paired_gap(rsteps, run, 900, steps, ctl, 1000, 0.0)
    assert fr["align"] == "fraction"
    assert abs(fr["se"] - fr["sd"] / np.sqrt(fr["n"])) < 1e-12
    assert 0.003 < fr["se"] < 0.006
    # same steps but different batches (TPU v4 vs H100 at d512, sd ~0.077): step-aligned, se given
    other = 3.0 - 0.01 + rng.normal(0, 0.1, 1000)
    hw = paired_gap(steps, other, 1000, steps, ctl, 1000, 0.0)
    assert hw["align"] == "step" and not hw["batch_matched"] and hw["sd"] > 0.1
    assert abs(hw["se"] - hw["sd"] / np.sqrt(hw["n"])) < 1e-12
    assert same["batch_matched"] and not fr["batch_matched"]


LOG_RESTART = """W20261207 00:50:26 levanter.tracker.wandb Step 1 is less than the current step 2252. Cowardly refusing to log metrics.
W20261207 00:52:34 levanter.tracker.wandb Step 502 is less than the current step 2252. Cowardly refusing to log metrics.
W20261207 00:54:42 levanter.tracker.wandb Step 1504 is less than the current step 2252. Cowardly refusing to log metrics.
"""


def test_refused_ranges_restart_from_scratch():
    assert refused_ranges(LOG_RESTART) == [(0, 2252)]
    rows = {0: "a", 1: "b", 2251: "c", 2252: "d", 3000: "e"}
    assert drop_ranges(rows, refused_ranges(LOG_RESTART)) == {2252: "d", 3000: "e"}


def test_refused_ranges_two_splices_and_checkpoint_resume():
    log = (LOG_RESTART.replace("2252", "2377")
           + "W Step 5001 is less than the current step 5803. Cowardly refusing to log metrics.\n"
           + "W Step 5400 is less than the current step 5803. Cowardly refusing to log metrics.\n")
    # second attempt from scratch hid steps 1-2376; third resumed from a checkpoint at 5000 and hid 5001-5802 only
    assert refused_ranges(log) == [(0, 2377), (5001, 5803)]
    rows = {s: s for s in (0, 100, 2377, 4000, 5000, 5001, 5802, 5803, 9000)}
    assert sorted(drop_ranges(rows, refused_ranges(log))) == [2377, 4000, 5000, 5803, 9000]


def test_refused_ranges_none():
    assert refused_ranges("") == [] and refused_ranges(None) == []
    assert drop_ranges({1: 1}, []) == {1: 1}


def test_fill_blocks_takes_touched_blocks_from_the_record():
    from calc import fill_blocks

    pts = {s: 9.0 for s in range(40)}  # W&B: abandoned attempt everywhere
    rec = {k: 2.0 for k in range(0, 40, 10)}
    out = fill_blocks(pts, rec, [(0, 22)])  # r14017-like: steps below 22 refused
    assert [out[s] for s in (0, 21, 25, 29)] == [2.0, 2.0, 2.0, 2.0]  # block 20 touches the range: whole block filled
    assert out[30] == 9.0 and sorted(out) == list(range(40))
    assert fill_blocks(pts, {}, [(0, 22)]) is pts and fill_blocks(pts, rec, []) is pts


def test_block_means_pairs_a_filled_side_without_batch_noise():
    """r14006 is filled from 10-step means below step 2377. Per step, a candidate on the same batches paired against it
    shows sd ~0.078 (it read as "TPU and H100 batches differ"); by blocks the batch noise cancels again."""
    from calc import block_means

    rng = np.random.default_rng(1)
    steps = np.arange(1000)
    batch = rng.normal(0, 0.08, 1000)  # shared batch noise
    ctl_step = 3.0 + batch
    ctl_filled = np.array([ctl_step[(s // 10) * 10:(s // 10) * 10 + 10].mean() for s in steps])
    cand = ctl_step - 0.005 + rng.normal(0, 0.002, 1000)
    per_step = paired_gap(steps, cand, 1000, steps, ctl_filled, 1000, 0.0)
    assert per_step["sd"] > 0.05 and not per_step["batch_matched"]
    bs, bc = block_means(steps, cand)
    ks, kc = block_means(steps, ctl_filled)
    assert bs[:2] == [5, 15] and len(bs) == 100
    blk = paired_gap(bs, bc, 1000, ks, kc, 1000, 0.0)
    assert blk["batch_matched"] and blk["sd"] < 0.002 and abs(blk["gap"] + 0.005) < 0.001


def test_block_means_drops_incomplete_blocks():
    """A running run's last block (r14297 logged to step 4458) or a block with a missing row holds fewer batches than
    its partner's full block; it is dropped, not averaged."""
    from calc import block_means

    steps = [s for s in range(0, 39) if s != 13]  # block 1 lacks step 13, block 3 is partial (30..38)
    c, m = block_means(steps, [float(s) for s in steps])
    assert c == [5, 25] and m == [4.5, 24.5]
    c, m = block_means(range(0, 100, 10), [1.0] * 10)  # logged every 10 steps: one point per block, all kept
    assert len(c) == 10
    assert block_means([], []) == ([], [])


def test_offset_adjusted_marks_tpu_vs_h100_passes_marginal():
    """Lead DECISIONS 04:40: a TPU candidate against an H100 control prints delta + 0.005, MARGINAL if > -0.003."""
    from calc import device_class, offset_adjusted

    assert device_class("v4-8") == "tpu" and device_class("h100") == "gpu" and device_class(None) is None
    o = offset_adjusted(-0.0116, "v4-8", "h100")
    assert abs(o["adjusted"] + 0.0066) < 1e-12 and not o["marginal"]
    assert offset_adjusted(-0.0041, "v4-32", "h100")["marginal"]  # a pass: -0.0041 + 0.005 = +0.0009
    o = offset_adjusted(0.0037, "v4-128-whole", "h100")           # r14299: a raw fail is not "marginal"
    assert not o["passed"] and not o["marginal"] and abs(o["adjusted"] - 0.0087) < 1e-12
    assert offset_adjusted(-0.0130, "h100", "h100") is None       # same hardware
    o = offset_adjusted(-0.0130, "h100", "v4-8")                  # H100 candidate on a TPU control: delta - 0.005
    assert abs(o["adjusted"] + 0.0180) < 1e-12 and not o["marginal"] and o["label"].startswith("H100 vs TPU")
    assert not offset_adjusted(0.0015, "h100", "v4-8")["passed"]      # raw +0.0015 fails whatever the adjustment
    assert offset_adjusted(-0.0035, "h100", "v4-8")["marginal"] is False  # pass, adjusted -0.0085: not marginal
    assert offset_adjusted(None, "v4-8", "h100") is None


def test_subset_fit_recovers_mains_and_pairs_and_residual_sd():
    """16-cell SCPN design (lead DECISIONS 10:10): an exact main + pairwise surface is recovered with zero residual;
    a triple-interaction term shows up in the residual sd over 5 dof; with 6 cells the pairs are not identified."""
    import itertools

    from calc import subset_fit

    main = {"S": -0.006, "C": -0.012, "P": -0.004, "N": -0.003}
    pair = {"SC": 0.002, "CN": 0.006, "CP": 0.004}
    cells = ["".join(c) for k in range(5) for c in itertools.combinations("SCPN", k)]
    assert len(cells) == 16

    def surface(key):
        return 0.01 + sum(main[f] for f in key) + sum(v for p, v in pair.items() if set(p) <= set(key))

    fit = subset_fit({k: surface(k) for k in cells})
    assert fit["dof"] == 5 and fit["residual_sd"] < 1e-12
    assert abs(fit["coef"]["C"] + 0.012) < 1e-12 and abs(fit["coef"]["CN"] - 0.006) < 1e-12
    assert abs(fit["coef"]["SP"]) < 1e-12

    vals = {k: surface(k) + (0.004 if k == "SCP" else 0.0) for k in cells}  # one triple effect
    fit = subset_fit(vals)
    assert fit["residual_sd"] > 0.001 and max(abs(r) for r in fit["residual"].values()) > 0.001

    six = {k: surface(k) for k in ("", "S", "C", "P", "N", "SCPN")}
    fit = subset_fit(six)
    assert abs(fit["coef"]["S"] + 0.006) < 1e-12            # mains are fixed by the single-factor cells
    assert fit["coef"]["SC"] is None and fit["dof"] == 0 and fit["residual_sd"] is None


def test_subset_fit_hw_recovers_hardware_offset_with_se():
    """Lead DECISIONS 12:25: 10 Muon cells on TPU, 6 on H100, none and S on both pools. An exact surface plus a TPU
    offset of -0.005 is recovered with zero residual; noise on one anchor gives a nonzero se; with only the six H100
    cells and the none anchor the offset is that anchor's difference and has no se (no dof)."""
    import itertools

    from calc import subset_fit_hw

    main = {"S": -0.006, "C": -0.012, "P": -0.004, "N": -0.003}
    pair = {"SC": 0.002, "CN": 0.006}
    cells = ["".join(c) for k in range(5) for c in itertools.combinations("SCPN", k)]
    h100 = {"", "S", "C", "P", "N", "SCPN"}

    def surface(key, tpu):
        return sum(main[f] for f in key) + sum(v for p, v in pair.items() if set(p) <= set(key)) - 0.005 * tpu

    obs = [(k, k not in h100, surface(k, k not in h100)) for k in cells] + [("", True, surface("", 1)),
                                                                           ("S", True, surface("S", 1))]
    fit = subset_fit_hw(obs)
    assert fit["n_cells"] == 18 and fit["dof"] == 6 and fit["residual_sd"] < 1e-12
    assert abs(fit["coef"]["hardware"] + 0.005) < 1e-12 and abs(fit["coef"]["CN"] - 0.006) < 1e-12
    assert abs(fit["fitted"][("", True)] + 0.005) < 1e-12 and abs(fit["fitted"][("", False)]) < 1e-12  # (key, tpu)

    noisy = [(k, t, v + (0.003 if (k, t) == ("S", True) else 0.0)) for k, t, v in obs]
    fit = subset_fit_hw(noisy)
    assert fit["hardware_se"] is not None and fit["hardware_se"] > 0.0005
    assert -0.005 < fit["coef"]["hardware"] < -0.0035  # pulled toward S's direct offset -0.002

    few = [(k, False, surface(k, 0)) for k in h100] + [("", True, surface("", 1) + 0.001)]
    fit = subset_fit_hw(few)
    assert abs(fit["coef"]["hardware"] + 0.004) < 1e-12 and fit["hardware_se"] is None and fit["coef"]["SC"] is None


def test_move_rule_on_needs_margin_off_needs_any_gain():
    """Lead DECISIONS 10:24: ON needs >= 0.003, OFF any improvement, lowest of the qualifying, stop when none."""
    from calc import move_rule_search

    d = {"": 0.0, "S": -0.009, "C": -0.012, "SC": -0.014, "O": -0.019, "OS": -0.020, "OC": -0.013}
    # from none: ON S/C/O all qualify, lowest is O (-0.019); from O: OS gains only 0.001 (< 0.003), OC is worse, OFF O
    # back to none is worse -> stop at O
    assert move_rule_search(d) == ["", "O"]
    # a smaller subset that is better at all beats a larger one: from SC, OFF S gives C (-0.012) worse, OFF C gives S
    # worse; ON O (OSC) missing; stop
    assert move_rule_search(d, start="SC") == ["SC"]
    d2 = {"": 0.0, "S": -0.010, "SC": -0.009}
    assert move_rule_search(d2, start="SC") == ["SC", "S"]  # OFF C improves (by 0.001): taken
    assert move_rule_search({"": 0.0, "S": -0.0029}) == [""]  # ON short of the margin
    assert move_rule_search({"": 0.0, "S": -0.0030}) == ["", "S"]


def test_on_off_contrast_pairs_cells_with_and_without_the_feature():
    from calc import on_off_contrast

    d = {"": 0.0, "S": -0.009, "SP": -0.01, "O": -0.019, "OS": -0.020, "OC": -0.013}
    c = on_off_contrast(d, "O", "SCN")
    assert set(c) == {"", "S"} and abs(c[""] + 0.019) < 1e-12 and abs(c["S"] + 0.011) < 1e-12


def test_equal_time_pick_star_and_safe_cell_rule():
    """Lead 10:40: moves on equal-steps deltas; a pick slower than x1.01 is judged by its one equal-time speedrun, and
    an equal-time-safe cell that beats that value under the move rule wins."""
    from calc import equal_time_pick

    d = {"": 0.0, "S": -0.0093, "C": -0.0121, "SC": -0.0160, "O": -0.0192}
    ratio = {"": 1.0, "S": 0.997, "C": 1.017, "SC": 1.009, "O": 1.037}
    o = equal_time_pick(d, ratio, {})
    assert o["pick"] == "O" and o["winner"] == "O" and "needs its one equal-time speedrun" in o["why"]
    o = equal_time_pick(d, ratio, {"O": -0.0107})   # r14365: OKLS at equal time
    assert o["safe_path"] == ["", "S", "SC"] and o["winner"] == "SC"  # -0.0160 < -0.0107 (non-nested: lower wins)
    o = equal_time_pick(d, ratio, {"O": -0.0200})
    assert o["winner"] == "O"
    d2 = {"": 0.0, "S": -0.005}
    o = equal_time_pick(d2, {"": 1.0, "S": 1.0}, {})
    assert o["winner"] == "S" and o["why"].startswith("equal-time safe")
