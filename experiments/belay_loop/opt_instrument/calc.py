"""Pure numerics for the instrument tools (numpy only; unit-tested in test_calc.py)."""

from __future__ import annotations

import re

import numpy as np


UNMATCHED_SD = 0.02
"""A step-aligned per-point sd above this means the pairs do not share batches (same-hardware pairs: ~0.001-0.006)."""


def paired_gap(run_steps, run_loss, run_total, ctl_steps, ctl_loss, ctl_total, f0: float, f1: float = 1.0) -> dict:
    """Mean train-loss gap (run - control) over training fraction [f0, f1].

    Equal step counts: pair on identical logged steps. Different step counts (equal-time runs): put both on the
    fraction of training (step / total) and interpolate the run onto the control's logged fractions.
    Returns gap, the number of paired points, the alignment used, the realized fraction span, the sd of the per-point
    differences and, when the pairs don't share batches (fraction alignment, or step-aligned sd > UNMATCHED_SD), the
    standard error of the gap from batch noise.
    """
    rs, rl = np.asarray(run_steps, float), np.asarray(run_loss, float)
    cs, cl = np.asarray(ctl_steps, float), np.asarray(ctl_loss, float)
    if run_total == ctl_total:
        common, ri, ci = np.intersect1d(rs, cs, return_indices=True)
        frac = common / ctl_total
        keep = (frac >= f0) & (frac <= f1)
        d = rl[ri][keep] - cl[ci][keep]
        align, span = "step", frac[keep]
    else:
        rf, cf = rs / run_total, cs / ctl_total
        keep = (cf >= f0) & (cf <= f1) & (cf >= rf.min()) & (cf <= rf.max())
        d = np.interp(cf[keep], rf, rl) - cl[keep]
        align, span = "fraction", cf[keep]
    if d.size == 0:
        return {"gap": None, "n": 0, "align": align, "span": None}
    out = {"gap": float(d.mean()), "n": int(d.size), "align": align, "span": (float(span.min()), float(span.max())),
           "sd": float(d.std())}
    # Fraction alignment pairs different steps, i.e. different batches, so the per-point differences are mostly
    # independent batch noise and sd/sqrt(n) is the gap's standard error from it. Step alignment pairs the same batches
    # (same seed; also across TPU v4 and H100: sd ~0.002 at d512): the differences drift slowly (strongly
    # autocorrelated) and no per-point standard error is given. A step-aligned sd above UNMATCHED_SD means the pairs
    # don't share batches, and the se is given. (A side filled from 10-step means must be paired by blocks first:
    # block_means; paired.py does.)
    out["batch_matched"] = align == "step" and out["sd"] <= UNMATCHED_SD
    out["se"] = None if out["batch_matched"] else float(d.std() / np.sqrt(d.size))
    return out


def stitch(per_run, start=None) -> dict:
    """Merge per-run {step: {key: value}} dicts (oldest run first) into one history.

    A later run replaces every earlier row at or after its own start step (its first logged train step, given in
    `start`, else its first row): a restart from scratch or a resume from an older checkpoint retrains those steps, so
    the abandoned attempt's later steps must not survive past the point where the new attempt has got to. Rows at the
    same step from the same run are merged key by key.
    """
    merged: dict = {}
    for i, rows in enumerate(per_run):
        if not rows:
            continue
        first = start[i] if start is not None and start[i] is not None else min(rows)
        for s in [s for s in merged if s >= first]:
            del merged[s]
        for s in sorted(rows):
            merged.setdefault(s, {}).update(rows[s])
    return merged


def refused_ranges(log_text: str) -> list:
    """Step ranges [lo, hi) of a W&B run that belong to an abandoned attempt, from levanter's refusal warnings.

    An arm restarted into its old W&B run (before the 2026-12-06 restart fixes) logs "Step X is less than the current
    step N. Cowardly refusing to log metrics" while its new attempt is below N: the run's steps X..N-1 are the old
    attempt's, and the new attempt appears only from N on. One range per distinct N, from the smallest refused X
    (from step 0 for a restart from scratch, the resume step for a checkpoint resume). Steps before a checkpoint resume are
    the trajectory the new attempt continues, so they are kept.
    """
    lo: dict = {}
    for m in re.finditer(r"Step (\d+) is less than the current step (\d+)", log_text or ""):
        x, n = int(m.group(1)), int(m.group(2))
        lo[n] = min(lo.get(n, x), x)
    # a restart from scratch (first refused step 1) also replaces step 0
    return sorted((0 if lo[n] <= 1 else lo[n], n) for n in lo)


def drop_ranges(rows: dict, ranges) -> dict:
    """rows {step: ...} without the steps that fall in any [lo, hi) range."""
    if not ranges:
        return rows
    return {s: v for s, v in rows.items() if not any(lo <= s < hi for lo, hi in ranges)}


def fill_blocks(points: dict, every10: dict, ranges) -> dict:
    """{step: loss} with the dropped [lo, hi) ranges filled from the finishing attempt's 10-step means
    (result.json train_loss_every10: block k = mean of steps k..k+9). A block that touches a range is taken from the
    record whole, so every block mean is exactly the finishing attempt's (the report's rule, report/wb.py). r14017:
    a from-scratch rerun after attempt 1 reached step 3029 had every step refused by W&B, so its train curve exists
    only in the record."""
    if not ranges or not every10:
        return points
    blocks = {k for k in every10 if any(lo < k + 10 and k < hi for lo, hi in ranges)}
    out = {s: v for s, v in points.items()
           if not any(lo <= s < hi for lo, hi in ranges) and (s // 10) * 10 not in blocks}
    out.update({s: every10[k] for k in blocks for s in range(k, k + 10)})
    return out


def block_means(steps, vals, size: int = 10) -> tuple:
    """(block centers, block means) of a step series over aligned blocks k*size..k*size+size-1. Pairing a side filled
    from the finishing attempt's 10-step means (fill_blocks) against a per-step side must go by blocks: per step, the
    filled side's flat block mean against the other side's per-step losses leaves the whole batch noise in (sd ~0.078
    at d512, r14006's filled steps < 2377), which read as "TPU and H100 batches differ" on 2026-12-07 when they don't
    (sd 0.002 past 2377).

    Only complete blocks are kept (as many points as the fullest block): a running run's last block, or one with a
    missing W&B row, averages fewer batches than its partner's and would put batch noise back in (r14297 logged to
    step 4458: its 9-step last block against r14006's 10-step one raised the block sd from 0.0017 to 0.0073)."""
    acc: dict = {}
    for s, v in zip(steps, vals):
        acc.setdefault(int(s) // size, []).append(float(v))
    full = max((len(v) for v in acc.values()), default=0)
    ks = [k for k in sorted(acc) if len(acc[k]) == full]
    return [k * size + size // 2 for k in ks], [float(np.mean(acc[k])) for k in ks]


def window_mean(steps, vals, lo, hi) -> np.ndarray:
    """Mean of vals over steps in (lo, hi] for each pair; vectorized via cumulative sums on sorted steps."""
    steps, vals = np.asarray(steps, float), np.asarray(vals, float)
    cs = np.concatenate([[0.0], np.cumsum(vals)])
    a = np.searchsorted(steps, lo, side="right")
    b = np.searchsorted(steps, hi, side="right")
    n = np.maximum(b - a, 1)
    return (cs[b] - cs[a]) / n


def trailing_median(steps, vals, window: float) -> np.ndarray:
    """Median of vals over steps in [s - window, s) for each logged step s (NaN when empty)."""
    steps, vals = np.asarray(steps, float), np.asarray(vals, float)
    out = np.full(steps.shape, np.nan)
    a = np.searchsorted(steps, steps - window, side="left")
    for i in range(len(steps)):
        if i > a[i]:
            out[i] = np.median(vals[a[i]:i])
    return out


def flag_jumps(steps, loss, gsteps, gnorm, loss_excess=0.02, grad_ratio=10.0, window=300.0, mean_over=10.0,
               skip=300.0, merge=50.0) -> dict:
    """Amendment-1 item-3 jump flags.

    A logged step s is flagged when the mean train loss over (s - mean_over, s] is more than `loss_excess` above its
    trailing `window`-step median (of that same mean) AND the grad norm at s is more than `grad_ratio` x its trailing
    `window`-step median. Flagged steps within `merge` steps are one event. Steps before `skip` are ignored (the
    trailing median is not defined yet). Also returns loss-only and grad-only exceedances so a threshold can be read
    against the data, and the largest of each.
    """
    steps, loss = np.asarray(steps, float), np.asarray(loss, float)
    gsteps, gnorm = np.asarray(gsteps, float), np.asarray(gnorm, float)
    l10 = window_mean(steps, loss, steps - mean_over, steps)
    lmed = trailing_median(steps, l10, window)
    gmed_at_g = trailing_median(gsteps, gnorm, window)
    # grad norm and its trailing median at each loss step (nearest logged grad step at or before s)
    gi = np.clip(np.searchsorted(gsteps, steps, side="right") - 1, 0, len(gsteps) - 1)
    g, gmed = gnorm[gi], gmed_at_g[gi]
    ok = (steps >= skip) & np.isfinite(lmed) & np.isfinite(gmed) & (np.abs(gsteps[gi] - steps) <= mean_over)
    exc = l10 - lmed
    ratio = g / np.where(gmed > 0, gmed, np.nan)
    lflag = ok & (exc > loss_excess)
    gflag = ok & (ratio > grad_ratio)
    both = lflag & gflag

    def events(mask):
        ev = []
        for i in np.flatnonzero(mask):
            if ev and steps[i] - ev[-1]["end"] <= merge:
                e = ev[-1]
                e["end"] = steps[i]
                if exc[i] > e["loss_excess"]:
                    e.update(step=int(steps[i]), loss_excess=float(exc[i]))
                e["grad_ratio"] = max(e["grad_ratio"], float(ratio[i]))
                e["grad"] = max(e["grad"], float(g[i]))
            else:
                ev.append({"start": steps[i], "end": steps[i], "step": int(steps[i]), "loss_excess": float(exc[i]),
                           "grad_ratio": float(ratio[i]), "grad": float(g[i]), "grad_median": float(gmed[i])})
        return ev

    out = {"flagged": events(both), "loss_only": events(lflag & ~gflag), "grad_only": events(gflag & ~lflag)}
    finite = ok & np.isfinite(exc)
    out["max_loss_excess"] = (float(exc[finite].max()), int(steps[finite][np.argmax(exc[finite])])) if finite.any() else None
    fin_r = ok & np.isfinite(ratio)
    out["max_grad_ratio"] = (float(ratio[fin_r].max()), int(steps[fin_r][np.argmax(ratio[fin_r])])) if fin_r.any() else None
    return out


def growth_rates(fracs, norms, edges=(0.0, 0.25, 0.5, 0.75, 1.0)) -> list:
    """d log|W| / d(fraction of training) in each window [edges[i], edges[i+1]] (endpoint log-ratio / width)."""
    f, n = np.asarray(fracs, float), np.asarray(norms, float)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (f >= a) & (f <= b) & (n > 0)
        if sel.sum() < 2:
            out.append(None)
            continue
        fs, ns = f[sel], n[sel]
        out.append(float(np.log(ns[-1] / ns[0]) / max(fs[-1] - fs[0], 1e-9)))
    return out


def ratio_at_fraction(f_run, v_run, f_ref, v_ref, fracs) -> list:
    """v_run / v_ref at the given training fractions, each side interpolated on its own fraction axis
    (median over a +-1% fraction window to tame per-step noise)."""
    f_run, v_run = np.asarray(f_run, float), np.asarray(v_run, float)
    f_ref, v_ref = np.asarray(f_ref, float), np.asarray(v_ref, float)
    out = []
    for q in fracs:
        a = v_run[np.abs(f_run - q) <= 0.01]
        b = v_ref[np.abs(f_ref - q) <= 0.01]
        out.append(float(np.median(a) / np.median(b)) if a.size and b.size and np.median(b) > 0 else None)
    return out


TPU_H100_PALOMA_OFFSET = 0.005  # default v1 speedrun: TPU r13998 3.0174 vs H100 r14007 3.0227 (lead DECISIONS 04:40)
MARGINAL_ABOVE = -0.003         # a pass whose offset-adjusted delta is above this is MARGINAL (same rule)


def device_class(device: str | None) -> str | None:
    """'tpu' for TPU device names (v4-..., v5p-..., v6e-...), 'gpu' for the rest, None if unknown."""
    if not device:
        return None
    return "tpu" if device.lower().startswith("v") else "gpu"


def offset_adjusted(delta, cand_device, ctrl_device) -> dict | None:
    """Offset-adjusted Paloma delta across hardware (lead DECISIONS 2026-12-07 04:40, symmetric per lead 04:47): the
    verdict still uses the raw delta; the row also prints delta + 0.005 for a TPU candidate on an H100 control (TPU ends
    ~0.005 lower at the speedrun) or delta - 0.005 for an H100 candidate on a TPU control. MARGINAL marks a pass only:
    the raw delta leads by the d512/d768 margin (<= -0.003) but the adjusted one does not (> -0.003); a raw delta that
    already fails is not marginal (r14299, d768 bundle: +0.0037 raw read "MARGINAL" before this). None for
    same-hardware pairs, unknown hardware, or no delta."""
    pair = (device_class(cand_device), device_class(ctrl_device))
    sign = {("tpu", "gpu"): 1.0, ("gpu", "tpu"): -1.0}.get(pair)
    if delta is None or sign is None:
        return None
    adj = float(delta) + sign * TPU_H100_PALOMA_OFFSET
    passed = float(delta) <= MARGINAL_ABOVE
    return {"adjusted": adj, "passed": passed, "marginal": passed and adj > MARGINAL_ABOVE, "label": "TPU vs H100: Δ+0.005" if sign > 0
            else "H100 vs TPU: Δ−0.005"}


def subset_fit(values: dict, factors: str = "SCPN") -> dict:
    """Least-squares fit of a 2^k subset design: value = b0 + sum_i main_i x_i + sum_{i<j} pair_ij x_i x_j, with x_i in
    {0, 1} (1 = factor i on). `values` maps a subset key (letters of `factors` in any order; "" = none) to its value
    (here Paloma delta vs none). Main effects are "adding i to none"; a pair is the extra from adding both i and j beyond
    the two mains. Returns the coefficients, per-cell fitted values and residuals, and the residual sd over the
    remaining degrees of freedom (16 cells - 11 parameters = 5 for SCPN; None if no dof is left). Rank-deficient
    designs (too few cells) return None for the coefficients they cannot fix (lead DECISIONS 2026-12-07 10:10)."""
    import itertools

    for key in values:
        assert set(key) <= set(factors) and len(set(key)) == len(key), f"bad subset key {key!r}"
    pairs = list(itertools.combinations(factors, 2))
    names = ["intercept"] + list(factors) + ["".join(p) for p in pairs]
    keys = sorted(values, key=lambda k: (len(k), [factors.index(c) for c in k]))

    def row(key):
        on = set(key)
        return [1.0] + [float(f in on) for f in factors] + [float(a in on and b in on) for a, b in pairs]

    X = np.array([row(k) for k in keys])
    y = np.array([float(values[k]) for k in keys])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    rank = int(np.linalg.matrix_rank(X))
    # a coefficient is identified when its unit vector lies in the row space of X
    P = np.linalg.pinv(X) @ X
    ident = [bool(np.allclose(P[:, j], np.eye(len(names))[:, j], atol=1e-8)) for j in range(len(names))]
    dof = len(keys) - rank
    resid = y - fitted
    sd = float(np.sqrt(np.sum(resid ** 2) / dof)) if dof > 0 else None
    return {"coef": {n: (float(c) if ok else None) for n, c, ok in zip(names, coef, ident)},
            "fitted": {k: float(f) for k, f in zip(keys, fitted)},
            "residual": {k: float(r) for k, r in zip(keys, resid)},
            "residual_sd": sd, "dof": dof, "n_cells": len(keys), "rank": rank}


def subset_fit_hw(obs, factors: str = "SCPN") -> dict:
    """subset_fit with a hardware intercept (lead DECISIONS 2026-12-07 12:25): value = b0 + hw * tpu + mains + pairs.
    `obs` is a list of (subset key, tpu: bool, value), value = Paloma minus the H100 "none" run's; a config run on both
    pools gives two observations (the anchors: none and S at the speedrun). "hardware" is the TPU - H100 offset, and
    "hardware_se" its standard error from the residual sd (None without residual dof). fitted/residual are keyed by
    (key, tpu). Unidentified coefficients are None, as in subset_fit."""
    import itertools

    for key, _, _ in obs:
        assert set(key) <= set(factors) and len(set(key)) == len(key), f"bad subset key {key!r}"
    pairs = list(itertools.combinations(factors, 2))
    names = ["intercept", "hardware"] + list(factors) + ["".join(p) for p in pairs]
    X = np.array([[1.0, float(t)] + [float(f in k) for f in factors] + [float(a in k and b in k) for a, b in pairs]
                  for k, t, _ in obs])
    y = np.array([float(v) for _, _, v in obs])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    rank = int(np.linalg.matrix_rank(X))
    P = np.linalg.pinv(X) @ X
    ident = [bool(np.allclose(P[:, j], np.eye(len(names))[:, j], atol=1e-8)) for j in range(len(names))]
    dof = len(obs) - rank
    resid = y - fitted
    sd = float(np.sqrt(np.sum(resid ** 2) / dof)) if dof > 0 else None
    # var(coef_h) = sd^2 * [(X'X)^+]_hh; for an identified coefficient this does not depend on the generalized inverse
    se = float(sd * np.sqrt(np.linalg.pinv(X.T @ X)[1, 1])) if sd is not None and ident[1] else None
    ids = [(k, bool(t)) for k, t, _ in obs]
    return {"coef": {n: (float(c) if ok else None) for n, c, ok in zip(names, coef, ident)}, "hardware_se": se,
            "fitted": {i: float(f) for i, f in zip(ids, fitted)}, "residual": {i: float(r) for i, r in zip(ids, resid)},
            "residual_sd": sd, "dof": dof, "n_cells": len(obs), "rank": rank}


ON_MARGIN = 0.003  # move rule (lead DECISIONS 2026-12-07 10:24): turning a feature ON needs >= 0.003 Paloma improvement


def move_rule_search(deltas: dict, start: str = "", on_margin: float = ON_MARGIN) -> list:
    """Coordinate descent over a table of configs by the move rule (lead DECISIONS 2026-12-07 10:24). `deltas` maps a
    config key (a set of feature letters as a string; "" = default v1) to its Paloma delta. From `start`, the moves are
    the configs in the table that differ by one feature: ON (adds it) qualifies if it improves by >= on_margin, OFF
    (drops it) if it improves at all. Several qualify: take the lowest; none: stop. Returns the path of keys, start
    first. A config missing from the table is not a move (e.g. OKLS + Polar Express does not exist)."""
    by_set = {frozenset(k): k for k in deltas}
    cur = start
    path = [cur]
    while True:
        here = frozenset(cur)
        moves = []
        for s, k in by_set.items():
            if len(s ^ here) != 1:
                continue
            gain = deltas[cur] - deltas[k]
            if (gain >= on_margin - 1e-12) if len(s) > len(here) else (gain > 0):
                moves.append((deltas[k], k))
        if not moves:
            return path
        cur = min(moves)[1]
        if cur in path:  # cannot happen with a strict improvement each move; guard anyway
            return path
        path.append(cur)


def on_off_contrast(deltas: dict, feature: str, others: str) -> dict:
    """{subset of `others`: delta(feature + subset) - delta(subset)} over the subsets present with and without the
    feature (the OKLS on/off contrast on the S/C/N cells both halves share)."""
    out = {}
    for k in deltas:
        if feature in k or not set(k) <= set(others):
            continue
        on = next((j for j in deltas if set(j) == set(k) | {feature}), None)
        if on is not None:
            out[k] = deltas[on] - deltas[k]
    return out


EQUAL_TIME_SAFE = 1.01  # a config whose step-time ratio is <= this counts as equal-time safe (lead 2026-12-07 10:40)


def equal_time_pick(deltas: dict, ratios: dict, eq_deltas: dict, safe: float = EQUAL_TIME_SAFE,
                    on_margin: float = ON_MARGIN) -> dict:
    """The table's pick judged at equal time (lead 2026-12-07 10:40). X = the move-rule pick on equal-steps deltas.
    If X's step ratio is <= `safe`, X stands. Otherwise X needs its one equal-time speedrun (`eq_deltas[X]`). With it,
    Y = the move-rule pick over the equal-time-safe configs only, and Y beats X's equal-time value under the move rule:
    Y a subset of X (fewer features): any improvement; Y a superset: >= on_margin; neither: lower wins."""
    path = move_rule_search(deltas, on_margin=on_margin)
    x = path[-1]
    out = {"path": path, "pick": x, "pick_ratio": ratios.get(x), "pick_equal_time": eq_deltas.get(x),
           "safe_path": None, "winner": x}
    r = ratios.get(x)
    if r is None or r <= safe:
        out["why"] = "equal-time safe (ratio <= %.2f)" % safe if r is not None else "no step-time ratio"
        return out
    if x not in eq_deltas:
        out["why"] = "ratio > %.2f: needs its one equal-time speedrun before stage 2" % safe
        return out
    safe_cells = {k: v for k, v in deltas.items() if ratios.get(k) is not None and ratios[k] <= safe}
    if "" not in safe_cells:
        out["why"] = "no equal-time-safe start (default v1 missing)"
        return out
    sp = move_rule_search(safe_cells, on_margin=on_margin)
    y = sp[-1]
    out["safe_path"] = sp
    xe, ye = eq_deltas[x], deltas[y]
    if set(y) < set(x):
        y_wins = ye < xe
    elif set(y) > set(x):
        y_wins = ye <= xe - on_margin + 1e-12
    else:
        y_wins = ye < xe
    out["winner"] = y if y_wins else x
    out["why"] = (f"{y or 'none'} ({ye:+.4f}, equal-time safe) {'beats' if y_wins else 'does not beat'} "
                  f"{x or 'none'} at equal time ({xe:+.4f})")
    return out
