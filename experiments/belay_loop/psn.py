# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node psn: per-slice radius for nonsi + tl-d's schedule at the d512 speedrun.

Candidate: nonsi + tl-d's schedule (LR x1, radius rate x1) with every learned-radius slice's initial radius set to
that slice's end Frobenius norm in tuned MuonC + schedule (lambda 0.2, LR x1, seed 0; bmt arm r1732), in two cells:
``learned`` (the log-radius learns from there) and ``frozen`` (the slice keeps that size, only the direction trains).
Frozen scale-invariant families (``RADIAL_FROZEN``), the AdamH head and the Adam groups are nonsi's.

Commands (``ARM_MODULE=experiments.belay_loop.psn bash experiments/belay_loop/arm.sh <cpu|gpu> <command>``):
  table  (CPU) read r1732's W&B summary, map every learned slice of the d512 nonsi-tld param tree to its
         ``params/norm`` key (all must exist), write the table, then run the real d512 init through
         ``scale_initial_params`` with it: each learned slice must match the table within 1e-4 (relative), every other
         leaf must be bitwise the plain init. The table is printed and kept under ``$LOOP_GCS_DIR/keep/``.
  smoke  (GPU) the committed table: 50-step runs of both cells (and the bar), no eval or checkpoints; the step-0
         logged per-slice norms must match the table within 1%; over 50 steps the frozen cell's learned slices and both
         cells' scale-invariant frozen slices keep their size, and the learned cell's learned slices move.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

PROJECT = "understanding-sam/research-loop-belay-wn"
SOURCE_RUN = "bs-r1732-d512-muonc-tld-m1-w0-2-a0-05-s0-n3030-1119180403"
SOURCE_ROW = "r1732"
SOURCE_STEPS = 3030
EVAL_KEY = "eval/paloma/macro_loss"
PREFIX = "params/norm/"
START_TOL = 0.01  # the plan's check: loaded radii within 1% of the table
INIT_TOL = 1e-4
SMOKE_STEPS = 50
KEEP_TOL = 1e-3  # a pinned slice's relative size change over the smoke
MOVE_MIN = 1e-3  # the learned cell's learned slices: largest relative size change must exceed this


def log(msg: str) -> None:
    print(f"[psn {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/psn"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def progress(fraction: float, **metrics) -> None:
    with open(run_dir() / "progress.jsonl", "a") as f:
        f.write(json.dumps({"fraction": round(fraction, 4), "metrics": metrics}) + "\n")


def family(key: str) -> str:
    import re

    return re.sub(r"[./](\d+)(?=[./]|$)", "", key)


# ---------------------------------------------------------------- comparison used by every psn training arm


def table_comparison(summary: dict) -> tuple[dict, dict]:
    """A run's first and last logged per-slice norms against the r0 table, on the table's slices."""
    from experiments.grug.fast_track.psn_radius import load_table

    from experiments.belay_loop.speedrun_arm import PSN_TABLE

    table = load_table(PSN_TABLE)
    first, last = summary.get("param_norms_first") or {}, summary.get("param_norms_last") or {}
    start = {k: first[PREFIX + k] / v for k, v in table.items() if PREFIX + k in first}
    end = {k: last[PREFIX + k] / v for k, v in table.items() if PREFIX + k in last}
    metrics: dict = {"psn_table_slices": len(table), "psn_slices_missing_end": len(table) - len(end)}
    state: dict = {}
    if start:
        metrics["psn_start_max_rel_diff_vs_table"] = max(abs(r - 1.0) for r in start.values())
        metrics["psn_start_median_over_table"] = statistics.median(start.values())
    if end:
        ratios = sorted(end.values())
        metrics["psn_end_over_table_median"] = statistics.median(ratios)
        metrics["psn_end_over_table_min"] = ratios[0]
        metrics["psn_end_over_table_max"] = ratios[-1]
        by_fam: dict = {}
        for k, r in end.items():
            by_fam.setdefault(family(k), []).append(r)
        for fam, rs in sorted(by_fam.items()):
            state[f"end_over_table/{fam}"] = statistics.median(rs)
        state["weight_matrix_norm_end_over_table_median"] = metrics["psn_end_over_table_median"]
    steps = summary.get("param_norm_steps") or []
    if steps:
        metrics["psn_norm_first_step"], metrics["psn_norm_last_step"] = steps[0], steps[-1]
    return metrics, state


# ---------------------------------------------------------------- table (CPU)


def wandb_norms(run_id: str) -> dict:
    import wandb

    api = wandb.Api(timeout=120)
    run = api.run(f"{PROJECT}/{run_id}")
    raw = dict(run.summary.items())
    norms = {}
    for k, v in raw.items():
        if isinstance(k, str) and k.startswith(PREFIX):
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                norms[k.removeprefix(PREFIX)] = x
    hidden = {k.removeprefix("hidden/norm/"): float(v) for k, v in raw.items()
              if isinstance(k, str) and k.startswith("hidden/norm/") and isinstance(v, (int, float))}  # fmt: skip
    return {"state": run.state, "step": raw.get("_step"), "loss": raw.get(EVAL_KEY), "norms": norms,
            "hidden": hidden, "url": run.url}  # fmt: skip


def d512_params(variant_cell: str, table_override: str | None = None):
    """The d512 speedrun config of a psn cell as its ladder arm builds it, and its abstract params on a 1-device mesh."""
    import dataclasses

    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, build_config, ladder_label, store
    from experiments.grug.fast_track.model import Transformer

    label, extra = ladder_label("nonsi-tld", 1.0, 0.1, 0.05, BASELINE_STEPS, psn=variant_cell)
    config, _ = build_config("nonsi-tld", 0, BASELINE_STEPS, f"checkpsn-{label}", f"{store()}/checkpsn/{label}", "d512",
                             extra)  # fmt: skip
    if table_override is not None:
        config = dataclasses.replace(config, optimizer=dataclasses.replace(config.optimizer, radial_r0_table=table_override))
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(config.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    return label, extra, config, params, mesh


def table_cmd(args) -> None:
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.belay_loop.speedrun_arm import bsn_label, store, write_json
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.psn_radius import learned_slices, path_string

    t0 = time.time()
    src = wandb_norms(SOURCE_RUN)
    log(f"{SOURCE_RUN}: state={src['state']} step={src['step']} loss={src['loss']} norm keys={len(src['norms'])}")
    if src["state"] != "finished" or not src["norms"]:
        raise RuntimeError(f"{SOURCE_RUN}: not a finished run with norms ({src['state']}, {len(src['norms'])} keys)")
    progress(0.2, source_keys=len(src["norms"]))

    label, extra, config, params, mesh = d512_params("learned")
    opt = config.optimizer
    if not (opt.radial_muonh == "nonsi" and opt.anneal_on and opt.radial_lr_mult == 1.0
            and opt.radial_rho_lr_mult == 1.0 and opt.radial_r0_mult == 1.0 and not opt.radial_radius_frozen):  # fmt: skip
        raise RuntimeError(f"psn learned cell is not nonsi-tld at LR x1, rho x1: {opt}")
    centre_label, centre_extra = bsn_label("nonsi-tld", 3030)
    learned_labels = opt.RADIAL_LEARNED_LABELS
    mask = opt.create_mask(params)
    slices = learned_slices(params, mask, learned_labels)
    missing = sorted(k for k in slices if k not in src["norms"])
    if missing:
        raise RuntimeError(f"{len(missing)} learned slices have no params/norm key in {SOURCE_RUN}: {missing[:20]}")
    table = {k: src["norms"][k] for k in sorted(slices)}
    fams = sorted({family(k) for k in table})
    # Every per-slice key of these families in W&B must be one of ours (a second index level would be a duplicate).
    extra_keys = sorted(k for k in src["norms"] if family(k) in fams and k not in table and ".stacked." not in k)
    # sqrt(sum slice^2) per family against the hidden-norm hook's family total (where logged)
    fam_sq: dict = {}
    for k, v in table.items():
        fam_sq[family(k).replace(".stacked", "")] = fam_sq.get(family(k).replace(".stacked", ""), 0.0) + v * v
    hidden_check = {}
    for fam, sq in fam_sq.items():
        for hk, hv in src["hidden"].items():
            if family(hk).replace(".stacked", "") == fam:
                hidden_check[fam] = math.sqrt(sq) / hv
    labels_by_family: dict = {}
    for path, lab in zip(jax.tree.leaves(leaf_key_paths(params)), jax.tree.leaves(mask), strict=True):
        labels_by_family.setdefault(family(path_string(path)), set()).add(lab)
    log(f"{len(table)} learned slices in {len(fams)} families; unmatched same-family W&B keys {len(extra_keys)}; "
        f"family total / hidden norm {hidden_check}")  # fmt: skip
    payload = {"source_run": SOURCE_RUN, "source_row": SOURCE_ROW, "source_cell": "muonc-tld lambda 0.2 LR x1 seed 0",
               "source_step": src["step"], "source_paloma_macro_loss": src["loss"], "source_url": src["url"],
               "learned_labels": list(learned_labels), "families": fams, "slices": table}  # fmt: skip
    progress(0.4, slices=len(table))

    # The real d512 init through scale_initial_params with this table (written to a temp file).
    tmp = Path(tempfile.mkdtemp()) / "psn_r0_table.json"
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    _, _, tconfig, _, _ = d512_params("learned", table_override=str(tmp))
    _, _, fconfig, _, _ = d512_params("frozen", table_override=str(tmp))
    names = [path_string(p) for p in jax.tree.leaves(leaf_key_paths(params))]
    labels = jax.tree.leaves(mask)

    def per_leaf_sq(opt_cfg, sliced: bool):
        def f(key):
            model = Transformer.init(tconfig.model, key=key)
            if opt_cfg is not None:
                model = opt_cfg.scale_initial_params(model)
            arrays = eqx.filter(model, eqx.is_array)
            out = []
            for x in jax.tree.leaves(arrays):
                x = x.astype(jnp.float32)
                axes = None if not sliced or x.ndim <= 2 else tuple(range(1, x.ndim))
                out.append(jnp.sum(jnp.square(x), axis=axes))
            return out

        with jax.set_mesh(mesh):
            return [jax.device_get(v) for v in jax.jit(f)(jax.random.key(0))]

    plain = per_leaf_sq(None, True)
    scaled = per_leaf_sq(tconfig.optimizer, True)
    scaled_frozen_cfg = per_leaf_sq(fconfig.optimizer, True)
    if not (len(plain) == len(scaled) == len(names)):
        raise RuntimeError(f"leaf counts differ: {len(plain)} {len(scaled)} {len(names)}")
    import numpy as np

    worst, others_bitwise, init_ratio = 0.0, True, []
    for name, lab, a, b, c in zip(names, labels, plain, scaled, scaled_frozen_cfg, strict=True):
        a, b, c = np.atleast_1d(np.asarray(a)), np.atleast_1d(np.asarray(b)), np.atleast_1d(np.asarray(c))
        if not np.array_equal(b, c):
            raise RuntimeError(f"{name}: learned and frozen cells' inits differ")
        if lab in learned_labels:
            keys = [k for k, (leaf, _) in slices.items() if leaf == name]
            keys.sort(key=lambda k: slices[k][1])
            got = np.sqrt(b)
            want = np.asarray([table[k] for k in keys])
            if got.shape != want.shape:
                raise RuntimeError(f"{name}: {got.shape} slices vs {want.shape} table entries")
            worst = max(worst, float(np.max(np.abs(got / want - 1.0))))
            init_ratio += list(want / np.sqrt(a))
        elif not np.array_equal(a, b):
            others_bitwise = False
            log(f"{name} ({lab}): not bitwise the plain init")
    checks = {
        "all_learned_slices_in_source": not missing,
        "init_matches_table": worst <= INIT_TOL,
        "other_leaves_bitwise_plain_init": others_bitwise,
        "head_and_si_frozen_present": {"adamh", "muonh"} <= set(labels),
        "frozen_cell_flag": fconfig.optimizer.radial_radius_frozen and not tconfig.optimizer.radial_radius_frozen,
        "centre_is_bsn_nonsi_tld": centre_label == "nonsi-tld",
    }
    metrics = {
        "table_slices": len(table),
        "table_families": len(fams),
        "unmatched_same_family_keys": len(extra_keys),
        "init_max_rel_diff_vs_table": worst,
        "table_over_plain_init_median": statistics.median(init_ratio),
        "table_over_plain_init_min": min(init_ratio),
        "table_over_plain_init_max": max(init_ratio),
        "family_total_over_hidden_norm_max_dev": max((abs(v - 1) for v in hidden_check.values()), default=-1.0),
        "source_paloma_macro_loss": float(src["loss"]) if src["loss"] is not None else -1.0,
        "checks_passed": float(all(checks.values())),
    }
    payload["init_check"] = {"checks": checks, **metrics, "unmatched_same_family_keys": extra_keys[:50],
                             "labels_by_family": {k: sorted(v) for k, v in labels_by_family.items()}}  # fmt: skip
    (run_dir() / "psn_r0_table.json").write_text(json.dumps(payload, indent=1, sort_keys=True))
    try:
        write_json(f"{os.environ.get('LOOP_GCS_DIR', store())}/keep/psn_r0_table.json", payload)
    except Exception as exc:  # noqa: BLE001
        log(f"could not keep the table in the store: {exc!r}")
    print("PSN_TABLE_JSON " + json.dumps(payload, sort_keys=True), flush=True)
    result = {"metrics": metrics, "state": {"checks": checks}, "cost": 0.0,
              "tracking_url": src["url"]}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    log(f"checks {checks}; metrics {metrics}")
    if not all(checks.values()):
        raise SystemExit(f"psn table check failed: {checks}")


# ---------------------------------------------------------------- smoke (GPU)


def smoke_cmd(args) -> None:
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, ladder_label, train_child, write_result
    from experiments.grug.fast_track.psn_radius import load_table

    from experiments.belay_loop.speedrun_arm import PSN_TABLE

    table = load_table(PSN_TABLE)
    os.environ["PSN_SLICE_NORMS"] = "1"
    cells = {"learned": ladder_label("nonsi-tld", 1.0, 0.1, 0.05, BASELINE_STEPS, psn="learned"),
             "frozen": ladder_label("nonsi-tld", 1.0, 0.1, 0.05, BASELINE_STEPS, psn="frozen"),
             "bar": ladder_label("muonc-tld", 1.0, 0.4, 0.05, BASELINE_STEPS)}  # fmt: skip
    variants = {"learned": "nonsi-tld", "frozen": "nonsi-tld", "bar": "muonc-tld"}
    runs, metrics, url = {}, {}, None
    for i, (cell, (label, extra)) in enumerate(cells.items()):
        tag = f"d512-{label}-s0-n{BASELINE_STEPS}-psnsmoke{SMOKE_STEPS}"
        summary = train_child(variants[cell], 0, BASELINE_STEPS, tag, i / 3, 1 / 3, rung="d512", extra_opt=extra,
                              stop_after=SMOKE_STEPS)  # fmt: skip
        runs[cell] = summary
        url = url or summary.get("tracking_url")
    # nonsi's scale-invariant frozen families (RADIAL_FROZEN): MLA w_dkv / w_q / w_uk and every MoE latent down-proj.
    si_frozen = ("stacked_blocks.attn.w_dkv", "stacked_blocks.attn.w_q", "stacked_blocks.attn.w_uk", "mlp.w_latent_down")
    checks = {}
    for cell in ("learned", "frozen", "bar"):
        s = runs[cell]
        first, last = s.get("param_norms_first") or {}, s.get("param_norms_last") or {}
        steps = s.get("param_norm_steps") or [None, None]
        metrics[f"{cell}/norm_steps_first"], metrics[f"{cell}/norm_steps_last"] = steps
        metrics[f"{cell}/train_loss_step{SMOKE_STEPS - 1}"] = (s.get("train_loss_by_step") or {}).get(str(SMOKE_STEPS - 1))
        metrics[f"{cell}/step_time_s"] = s.get("step_time_s")
        move_learned = [abs(last[PREFIX + k] / first[PREFIX + k] - 1) for k in table if PREFIX + k in first and PREFIX + k in last]
        move_si = [abs(last[k] / first[k] - 1) for k in first if k in last and k.startswith(PREFIX)
                   and family(k.removeprefix(PREFIX)).replace(".stacked", "").endswith(si_frozen)
                   and ".stacked." not in k]  # fmt: skip
        metrics[f"{cell}/learned_slices_max_rel_move"] = max(move_learned) if move_learned else -1.0
        metrics[f"{cell}/learned_slices_median_rel_move"] = statistics.median(move_learned) if move_learned else -1.0
        metrics[f"{cell}/si_frozen_slices_max_rel_move"] = max(move_si) if move_si else -1.0
        metrics[f"{cell}/si_frozen_slices_n"] = len(move_si)
        if cell != "bar":
            start = [abs(first[PREFIX + k] / v - 1) for k, v in table.items() if PREFIX + k in first]
            metrics[f"{cell}/start_max_rel_diff_vs_table"] = max(start) if start else -1.0
            checks[f"{cell}_all_slices_logged"] = len(start) == len(table) and len(move_learned) == len(table)
            checks[f"{cell}_start_within_1pct"] = bool(start) and max(start) <= START_TOL
            checks[f"{cell}_si_frozen_keep_size"] = bool(move_si) and max(move_si) <= KEEP_TOL
    checks["frozen_learned_slices_keep_size"] = 0 <= metrics["frozen/learned_slices_max_rel_move"] <= KEEP_TOL
    checks["learned_learned_slices_move"] = metrics["learned/learned_slices_max_rel_move"] > MOVE_MIN
    checks["losses_finite"] = all(isinstance(metrics[f"{c}/train_loss_step{SMOKE_STEPS - 1}"], float)
                                  and math.isfinite(metrics[f"{c}/train_loss_step{SMOKE_STEPS - 1}"]) for c in runs)  # fmt: skip
    metrics["checks_passed"] = float(all(checks.values()))
    log(f"smoke checks {checks}")
    write_result(metrics, {"checks": checks}, url, {"smoke_runs": {c: {k: v for k, v in s.items()
                 if k not in ("param_norms_first", "param_norms_last")} for c, s in runs.items()}})  # fmt: skip
    if not all(checks.values()):
        raise SystemExit(f"psn smoke failed: {checks}")


# ---------------------------------------------------------------- the node's read (CPU)

SEEDS = tuple(range(6))
PICK_SEEDS = (0, 1, 2)
SCORE_SEEDS = (3, 4, 5)
LEAD = -0.003
# t quantiles for the paired intervals (n = 3: df 2; n = 6: df 5)
T975 = {2: 4.302652729911275, 5: 2.570581835636314}
T95 = {2: 2.919985580355516, 5: 2.015048372669157}
# bmt's GB200 values of the bar (MuonC + schedule, lambda 0.4, LR x1), seeds 0-5 (r1756-r1761), for the H100 control
BAR_GB200 = {0: 3.0297560691833496, 1: 3.0263478755950928, 2: 3.026655673980713, 3: 3.0335049629211426,
             4: 3.0267114639282227, 5: 3.029542922973633}  # fmt: skip


def cell_labels() -> dict:
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, ladder_label

    return {"learned": ladder_label("nonsi-tld", 1.0, 0.1, 0.05, BASELINE_STEPS, psn="learned")[0],
            "frozen": ladder_label("nonsi-tld", 1.0, 0.1, 0.05, BASELINE_STEPS, psn="frozen")[0],
            "bar": ladder_label("muonc-tld", 1.0, 0.4, 0.05, BASELINE_STEPS)[0]}  # fmt: skip


def paired(a: dict, b: dict, seeds) -> dict:
    d = [a[s] - b[s] for s in seeds]
    n = len(d)
    mean = statistics.fmean(d)
    sd = statistics.stdev(d) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "n": n, "lo95": mean - T975[n - 1] * se, "hi95": mean + T975[n - 1] * se,
            "upper95_one_sided": mean + T95[n - 1] * se, "per_seed": {str(s): x for s, x in zip(seeds, d)}}  # fmt: skip


def rotation_per_run(entries: dict) -> dict:
    """Median over hidden Muon slices of the derived mid-window (30-60%) angle per step, per run (rot_read's rule)."""
    import wandb

    from experiments.belay_loop import rot_read as rr

    api = wandb.Api(timeout=180)
    out: dict = {}
    per_cell: dict = {}
    for (cell, seed), e in sorted(entries.items()):
        wid = (e.get("wandb_id") or (e.get("tracking_url") or "").rstrip("/").split("/")[-1])
        spec = {"proto": "speedrun", "label": f"psn-{cell}", "family": "muonc" if cell == "bar" else "nonsi",
                "variant": "muonc-tld" if cell == "bar" else "nonsi-tld", "lr_mult": 1.0,
                "matrix_wd": 0.4 if cell == "bar" else 0.1, "aux_wd": 0.05, "radial_lr_mult": 1.0, "rho_lr_mult": 1.0,
                "r0_mult": 1.0, "seed": seed, "ledger": e.get("loop_run_id"), "wandb": wid, "steps": e["num_steps"]}  # fmt: skip
        if cell not in per_cell:
            # the schedule (eta) does not depend on the r0 table or the seed; one build per cell
            sched = rr.schedule_of(spec)
            fam_shape, fam_label = rr.model_leaves(sched["config"], sched["config"].optimizer)
            muon = [f for f, labs in fam_label.items() if labs <= rr.MUON_LABELS and len(fam_shape.get(f, ())) == 1]
            shapes = {(next(iter(fam_shape[f]))[-2], next(iter(fam_shape[f]))[-1]) for f in muon}
            per_cell[cell] = (sched, fam_shape, fam_label, rr.kappa_table(shapes, sched["ns"]))
        sched, fam_shape, fam_label, kappa = per_cell[cell]
        data = rr.read_run(api, spec)
        ang = rr.angles(spec, data, sched, fam_shape, fam_label, kappa)
        mid = list(ang["win"]["mid"].values())
        early = list(ang["win"]["early"].values())
        anneal = list(ang["win"]["anneal"].values())
        out[(cell, seed)] = {"mid": statistics.median(mid) if mid else None,
                             "early": statistics.median(early) if early else None,
                             "anneal": statistics.median(anneal) if anneal else None, "slices": len(mid)}  # fmt: skip
        log(f"rotation {cell} s{seed}: {out[(cell, seed)]}")
    return out


def read_cmd(args) -> None:
    from experiments.belay_loop.speedrun_arm import BASELINE_STEPS, LAD_INDEX, read_json

    t0 = time.time()
    labels = cell_labels()
    wait_h = float(os.environ.get("LAD_WAIT_H", "8"))
    deadline = time.time() + wait_h * 3600
    entries: dict = {}
    while True:
        for cell, label in labels.items():
            for seed in SEEDS:
                if (cell, seed) in entries:
                    continue
                url = f"{LAD_INDEX}/d512-{label}-s{seed}-n{BASELINE_STEPS}.json"
                try:
                    e = read_json(url)
                except Exception as exc:  # noqa: BLE001
                    log(f"{url} unreadable now: {exc!r}")
                    e = None
                if e and e.get("paloma_macro_loss") is not None and e.get("num_steps") == BASELINE_STEPS:
                    entries[(cell, seed)] = e
        missing = [(c, s) for c in labels for s in SEEDS if (c, s) not in entries]
        progress(len(entries) / (len(labels) * len(SEEDS)) * 0.5, found=len(entries), missing=len(missing))
        if not missing or time.time() > deadline:
            break
        log(f"waiting for {len(missing)} index entries: {missing}")
        time.sleep(300)
    loss = {c: {s: entries[(c, s)]["paloma_macro_loss"] for s in SEEDS if (c, s) in entries} for c in labels}
    hw = {f"{c}/s{s}": entries[(c, s)].get("hardware") for (c, s) in entries}
    metrics: dict = {"runs_found": float(len(entries)), "runs_missing": float(len(missing))}
    for c in labels:
        for s, v in loss[c].items():
            metrics[f"loss/{c}/s{s}"] = v
    if missing:
        log(f"MISSING after {wait_h} h: {missing}")
    complete = all(len(loss[c]) == len(SEEDS) for c in labels)
    if not complete:
        (run_dir() / "result.json").write_text(json.dumps({"metrics": metrics, "state": {"missing": missing},
                                                           "cost": 0.0, "tracking_url": ""}, indent=1))  # fmt: skip
        raise SystemExit(f"psn read: incomplete ({missing}); no score")
    for c in labels:
        metrics[f"{c}/mean_s0_2"] = statistics.fmean(loss[c][s] for s in PICK_SEEDS)
        metrics[f"{c}/mean_s3_5"] = statistics.fmean(loss[c][s] for s in SCORE_SEEDS)
        metrics[f"{c}/mean_6seed"] = statistics.fmean(loss[c].values())
    pick = min(("learned", "frozen"), key=lambda c: metrics[f"{c}/mean_s0_2"])
    pick6 = min(("learned", "frozen"), key=lambda c: metrics[f"{c}/mean_6seed"])
    primary = paired(loss[pick], loss["bar"], SCORE_SEEDS)
    insample = paired(loss[pick6], loss["bar"], SEEDS)
    each = {c: paired(loss[c], loss["bar"], SEEDS) for c in ("learned", "frozen")}
    lf = paired(loss["learned"], loss["frozen"], SEEDS)
    metrics.update({
        "pick_is_frozen": float(pick == "frozen"),
        "pick6_is_frozen": float(pick6 == "frozen"),
        "psn_pick_minus_tuned_muonc_s3_5": primary["mean"],
        "psn_pick_minus_tuned_muonc_s3_5_upper95": primary["upper95_one_sided"],
        "psn_pick_minus_tuned_muonc_s3_5_lo95": primary["lo95"],
        "psn_pick_minus_tuned_muonc_s3_5_hi95": primary["hi95"],
        "psn_insample_pick_minus_tuned_muonc_6seed": insample["mean"],
        "psn_insample_pick_minus_tuned_muonc_6seed_upper95": insample["upper95_one_sided"],
        "psn_insample_pick_minus_tuned_muonc_6seed_lo95": insample["lo95"],
        "psn_insample_pick_minus_tuned_muonc_6seed_hi95": insample["hi95"],
        "psn_learned_minus_tuned_muonc_6seed": each["learned"]["mean"],
        "psn_learned_minus_tuned_muonc_6seed_lo95": each["learned"]["lo95"],
        "psn_learned_minus_tuned_muonc_6seed_hi95": each["learned"]["hi95"],
        "psn_frozen_minus_tuned_muonc_6seed": each["frozen"]["mean"],
        "psn_frozen_minus_tuned_muonc_6seed_lo95": each["frozen"]["lo95"],
        "psn_frozen_minus_tuned_muonc_6seed_hi95": each["frozen"]["hi95"],
        "psn_learned_minus_frozen_6seed": lf["mean"],
        "psn_learned_minus_frozen_6seed_lo95": lf["lo95"],
        "psn_learned_minus_frozen_6seed_hi95": lf["hi95"],
    })  # fmt: skip
    lead = (primary["mean"] <= LEAD and primary["upper95_one_sided"] < 0
            and insample["mean"] <= LEAD and insample["upper95_one_sided"] < 0)  # fmt: skip
    worse = primary["mean"] > -LEAD
    metrics["verdict_lead"] = float(lead)
    metrics["verdict_candidate_worse"] = float(worse and not lead)
    metrics["verdict_tie"] = float(not lead and not worse)
    # The H100 bar against bmt's GB200 lambda 0.4 seeds (the control: hardware noise only)
    bar_vs_gb200 = [loss["bar"][s] - BAR_GB200[s] for s in SEEDS]
    metrics["bar_h100_minus_bmt_gb200_mean"] = statistics.fmean(bar_vs_gb200)
    metrics["bar_h100_minus_bmt_gb200_max_abs"] = max(abs(x) for x in bar_vs_gb200)
    # End norms against the table (each arm's own comparison, in its index entry's summary)
    state: dict = {"hardware": hw, "pick": pick, "pick6": pick6, "primary": primary, "insample": insample,
                   "each_vs_bar": each, "learned_vs_frozen": lf}  # fmt: skip
    try:
        for c in labels:
            meds = []
            for s in SEEDS:
                m, st = table_comparison(entries[(c, s)])
                if "psn_end_over_table_median" in m:
                    meds.append(m["psn_end_over_table_median"])
                    if s == 0:
                        state[f"{c}/s0/end_over_table_by_family"] = {k: v for k, v in st.items()
                                                                     if k.startswith("end_over_table/")}  # fmt: skip
                    if c != "bar" and "psn_start_max_rel_diff_vs_table" in m:
                        metrics[f"{c}/s{s}/start_max_rel_diff_vs_table"] = m["psn_start_max_rel_diff_vs_table"]
            if meds:
                metrics[f"{c}/end_over_table_median"] = statistics.median(meds)
                metrics[f"{c}/end_over_table_median_seed_min"] = min(meds)
                metrics[f"{c}/end_over_table_median_seed_max"] = max(meds)
    except Exception as exc:  # noqa: BLE001
        log(f"end-norm comparison failed: {exc!r}")
        metrics["end_norm_read_error"] = 1.0
    progress(0.6, scored=1)
    # Mid-run rotation per step against the bar (rot_read's derivation; nonsi's angle is arctan(eta), radius-free)
    try:
        rot = rotation_per_run(entries)
        for c in labels:
            mids = [rot[(c, s)]["mid"] for s in SEEDS if rot.get((c, s), {}).get("mid") is not None]
            if mids:
                metrics[f"{c}/mid_rotation"] = statistics.fmean(mids)
        for c in ("learned", "frozen"):
            if f"{c}/mid_rotation" in metrics and "bar/mid_rotation" in metrics:
                metrics[f"{c}/mid_rotation_over_bar"] = metrics[f"{c}/mid_rotation"] / metrics["bar/mid_rotation"]
        state["rotation"] = {f"{c}/s{s}": v for (c, s), v in rot.items()}
    except Exception as exc:  # noqa: BLE001
        log(f"rotation read failed: {exc!r}")
        metrics["rotation_read_error"] = 1.0
    tracking = entries[(pick, SCORE_SEEDS[0])].get("tracking_url") or ""
    result = {"metrics": metrics, "state": state, "cost": 0.0, "tracking_url": tracking}
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    log(f"pick {pick} (6-seed pick {pick6}); primary {primary}; in-sample {insample}; lead={lead} worse={worse}; "
        f"took {time.time() - t0:.0f}s")  # fmt: skip
    print(json.dumps(result, indent=1, sort_keys=True, default=str))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("table")
    sub.add_parser("smoke")
    sub.add_parser("read")
    args = parser.parse_args(argv)
    {"table": table_cmd, "smoke": smoke_cmd, "read": read_cmd}[args.command](args)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
