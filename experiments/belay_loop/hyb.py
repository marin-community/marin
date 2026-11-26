# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node hyb (t0466, labelled mechanism test): where does WN's speedrun deficit live, if not in the Muon
matrices' rotation (htx)? A parameter-group crossover from step 0 (optimizer.hyb_group2).

Groups: (1) the Muon matrices (``HYB_MATRIX_LABELS``: hidden 2-D / stacked slices, GatedNorms, kda_beta, on MuonH /
radial MuonH or on MuonC); (2) everything else (head, embeddings, norm gains, biases, routers, every Adam-family group).

Cells (d512 ladder at 3030 steps, GB200 x4, LAD_INDEX index-hyb, one commit; every cell with ANGLE_PATH=log):
  bar      the frozen bar, MuonC + tl-d (LR x1, matrix decay 0.2, aux decay 0.05, x2.83 start) = htxb's bar cell.
  control  WN nonsi-tld x2.83 = htxb's control cell.
  hyb-a    WN's matrices (nonsi-tld, x2.83 r0, its learned radii and frozen set) + the bar's group 2 (MuonC's AdamW
           head, embeddings and gains at aux decay 0.05, the same tl-d head schedule and Adam LR, the same init).
  hyb-b    the bar's matrices (MuonC + tl-d, decay 0.2, x2.83 start) + WN's group 2 (AdamH head, MuonH's Adam groups).
Block 1 is seeds 4-7 (htxb's seeds: its bar and control are this commit's re-run references); block 2 seeds 8-11.

Read: per seed, each hybrid against both parents; hybA_fraction_gap_closed = mean(control - hyb-a) /
mean(control - bar) on block 1 (the node's prediction hybp1), pooled over both blocks too; hybB_fraction_inherited =
mean(hyb-b - bar) / mean(control - bar); the 2x2 factorial (matrix effect, group-2 effect, interaction); paired
last-50-step train-loss gaps; per-slice angle allocation of each hybrid's matrices against its matrix parent.

    python -m experiments.belay_loop.hyb check   (CPU: pytest test_hyb.py + the d512 cells' configs and masks)
    python -m experiments.belay_loop.hyb read    (LAD_INDEX = index-hyb; HYB_SEEDS = 4,...,11)
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys

BLOCK1 = (4, 5, 6, 7)
BLOCK2 = (8, 9, 10, 11)
SEEDS = BLOCK1 + BLOCK2
STEPS = 3030
RUNG = "d512"
R0 = 2.8284271247461903
CELLS = {
    "bar": dict(variant="muonc-tld", lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05, r0_mult=1.0, mc_init_mult=R0),
    "control": dict(variant="nonsi-tld", lr_mult=1.0, matrix_wd=0.1, aux_wd=0.1, r0_mult=R0, mc_init_mult=1.0),
    "hyb-a": dict(variant="hyb-a", lr_mult=1.0, matrix_wd=0.1, aux_wd=0.05, r0_mult=R0, mc_init_mult=1.0),
    "hyb-b": dict(variant="hyb-b", lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05, r0_mult=1.0, mc_init_mult=R0),
}
# htxb (r8395, commit 8c431ae0c, GB200): the same bar and control cells (ANGLE_PATH=log) at seeds 4-7.
HTXB = {
    "bar": {4: 3.023228645324707, 5: 3.014504909515381, 6: 3.0230002403259277, 7: 3.0182344913482666},
    "control": {4: 3.02512788772583, 5: 3.022947072982788, 6: 3.0320656299591064, 7: 3.028695583343506},
}
CLOSE = 2 / 3  # the node's decision threshold on hyb-a's fraction of the gap closed
LOSS_WINDOW = 50


def label(cell: str, steps: int = STEPS) -> str:
    from experiments.belay_loop.speedrun_arm import ladder_label

    c = CELLS[cell]
    out, _ = ladder_label(c["variant"], c["lr_mult"], c["matrix_wd"], c["aux_wd"], steps, 1.0, None, 1.0, 1.0,
                          c["r0_mult"], None, mc_init_mult=c["mc_init_mult"], mc_init_law=False)  # fmt: skip
    return out


def cell_tags(seeds=SEEDS, rung: str = RUNG, steps: int = STEPS) -> dict[str, dict[int, str]]:
    """This node's cells as ``ladder`` tags them (ANGLE_PATH=log adds ``-aplog``)."""
    from experiments.belay_loop.htx import _nsuffix

    ns = _nsuffix(rung, steps)
    return {cell: {s: f"{rung}-{label(cell, steps)}-aplog-s{s}{ns}" for s in seeds} for cell in CELLS}


def ladder_args(cell: str) -> list[str]:
    """The ``ladder`` flags of a cell (the arms' commands use exactly these)."""
    c = CELLS[cell]
    args = ["--variant", c["variant"]]
    if c["variant"] in ("muonc-tld", "hyb-b"):
        args += ["--lr-mult", repr(c["lr_mult"]), "--matrix-wd", repr(c["matrix_wd"]), "--aux-wd", repr(c["aux_wd"]),
                 "--mc-init-mult", repr(c["mc_init_mult"])]  # fmt: skip
    elif c["variant"] == "hyb-a":
        args += ["--aux-wd", repr(c["aux_wd"]), "--r0-mult", repr(c["r0_mult"])]
    else:
        args += ["--r0-mult", repr(c["r0_mult"])]
    return args


def _index() -> str:
    from experiments.belay_loop.speedrun_arm import LAD_INDEX

    return LAD_INDEX


# ------------------------------------------------------------------ read


def _paired(a: dict, b: dict, seeds) -> dict:
    ss = [s for s in seeds if s in a and s in b]
    d = [a[s] - b[s] for s in ss]
    out: dict = {"n": len(d), "per_seed": {str(s): v for s, v in zip(ss, d, strict=True)}}
    if d:
        out["mean"] = statistics.fmean(d)
        if len(d) > 1:
            out["se"] = statistics.stdev(d) / math.sqrt(len(d))
    return out


def _put(metrics: dict, name: str, p: dict) -> None:
    if "mean" not in p:
        return
    metrics[name] = p["mean"]
    metrics[f"{name}_n"] = float(p["n"])
    if "se" in p:
        metrics[f"{name}_se"] = p["se"]
    for s, d in p["per_seed"].items():
        metrics[f"{name}_s{s}"] = d


def _fractions(loss: dict, seeds, suffix: str, metrics: dict) -> list[int]:
    full = [s for s in seeds if all(s in loss[c] for c in CELLS)]
    if not full:
        return full
    gap = statistics.fmean([loss["control"][s] - loss["bar"][s] for s in full])
    closed = statistics.fmean([loss["control"][s] - loss["hyb-a"][s] for s in full])
    inherited = statistics.fmean([loss["hyb-b"][s] - loss["bar"][s] for s in full])
    metrics[f"gap_control_minus_bar{suffix}"] = gap
    metrics[f"seeds_complete{suffix}"] = float(len(full))
    if abs(gap) > 1e-9:
        metrics[f"hybA_fraction_gap_closed{suffix}"] = closed / gap
        metrics[f"hybB_fraction_inherited{suffix}"] = inherited / gap
    # 2x2 factorial on the seed means: rows = matrix rule (WN / C), columns = group-2 rule (WN / C).
    # WN-WN = control, C-C = bar, WN-C = hyb-a, C-WN = hyb-b.
    m = {c: statistics.fmean([loss[c][s] for s in full]) for c in CELLS}
    metrics[f"factorial_matrix_effect{suffix}"] = ((m["control"] + m["hyb-a"]) - (m["hyb-b"] + m["bar"])) / 2
    metrics[f"factorial_group2_effect{suffix}"] = ((m["control"] + m["hyb-b"]) - (m["hyb-a"] + m["bar"])) / 2
    metrics[f"factorial_interaction{suffix}"] = ((m["control"] - m["hyb-a"]) - (m["hyb-b"] - m["bar"])) / 2
    return full


def main_read() -> None:
    import numpy as np

    from experiments.belay_loop.htx import _end_family_norms, _jsonl, _train_last, family_window_ratio
    from experiments.belay_loop.speedrun_arm import read_json, write_result
    from experiments.grug.fast_track.angle_path_io import read_npz

    seeds = tuple(int(s) for s in os.environ.get("HYB_SEEDS", ",".join(map(str, SEEDS))).split(","))
    idx = _index()
    tags = cell_tags(seeds)
    loss: dict[str, dict[int, float]] = {c: {} for c in tags}
    train: dict[str, dict[int, float]] = {c: {} for c in tags}
    missing, hw = [], {}
    for cell, by_seed in tags.items():
        for s, tag in by_seed.items():
            e = read_json(f"{idx}/{tag}.json")
            if not e or e.get("paloma_macro_loss") is None:
                missing.append(tag)
                continue
            loss[cell][s] = float(e["paloma_macro_loss"])
            hw[tag] = str(e.get("hardware"))
            if (v := _train_last(e, int(e.get("num_steps") or STEPS))) is not None:
                train[cell][s] = v
    print("missing:", missing, flush=True)
    metrics: dict = {}
    pairs = {}
    for a, b in (("control", "bar"), ("hyb-a", "bar"), ("hyb-a", "control"), ("hyb-b", "bar"),
                 ("hyb-b", "control"), ("hyb-a", "hyb-b")):  # fmt: skip
        name = f"{a.replace('-', '')}_minus_{b.replace('-', '')}"
        for suffix, ss in (("", BLOCK1), ("_block2", BLOCK2), ("_pooled", seeds)):
            p = _paired(loss[a], loss[b], [s for s in ss if s in seeds])
            pairs[name + suffix] = p
            _put(metrics, name + suffix, p)
            tp = _paired(train[a], train[b], [s for s in ss if s in seeds])
            pairs["train50_" + name + suffix] = tp
            _put(metrics, "train50_" + name + suffix, tp)
    full1 = _fractions(loss, [s for s in BLOCK1 if s in seeds], "", metrics)
    _fractions(loss, [s for s in BLOCK2 if s in seeds], "_block2", metrics)
    full_all = _fractions(loss, seeds, "_pooled", metrics)
    for cell in tags:
        for s, v in loss[cell].items():
            metrics[f"{cell.replace('-', '')}_validation_loss_s{s}"] = v
    # this commit's bar and control against htxb's same cells (re-run differences on GB200, seeds 4-7)
    for cell in ("bar", "control"):
        p = _paired(loss[cell], HTXB[cell], BLOCK1)
        pairs[f"{cell}_rerun_minus_htxb"] = p
        _put(metrics, f"{cell}_rerun_minus_htxb", p)
    if "hybA_fraction_gap_closed" in metrics:
        metrics["outcome"] = 1.0 if metrics["hybA_fraction_gap_closed"] >= CLOSE else 2.0
    # per-slice angle of each hybrid's matrices against its matrix parent, and end family norms
    alloc: dict[str, list[float]] = {}
    end_norms: dict[str, dict] = {}
    load_errors = []
    for s in seeds:
        hist = {}
        for cell in CELLS:
            try:
                hist[cell] = read_npz(f"{idx}-apath/apath-{tags[cell][s]}.npz")
            except Exception as exc:  # noqa: BLE001
                load_errors.append(f"{cell} s{s} apath: {exc!r}")
            try:
                end_norms.setdefault(cell, {})[s] = _end_family_norms(
                    _jsonl(f"{idx}-angles/angles-{tags[cell][s]}.jsonl"))
            except Exception as exc:  # noqa: BLE001
                load_errors.append(f"{cell} s{s} angles: {exc!r}")
        for num, den in (("hyb-a", "control"), ("hyb-b", "bar"), ("control", "bar"), ("hyb-a", "bar")):
            if num in hist and den in hist:
                try:
                    for k, v in family_window_ratio(hist[num], "angle", hist[den], STEPS).items():
                        alloc.setdefault(f"{num.replace('-', '')}_over_{den}/{k}", []).append(v)
                except Exception as exc:  # noqa: BLE001
                    load_errors.append(f"{num}/{den} s{s} ratio: {exc!r}")
        for cell, h in hist.items():
            a = np.asarray(h["angle"], np.float64)[:STEPS]
            alloc.setdefault(f"{cell.replace('-', '')}_angle_area_mean_slice", []).append(float(np.mean(np.sum(a, 0))))
    for k, v in alloc.items():
        if "/all@" in k or k.endswith("_angle_area_mean_slice"):
            metrics[f"alloc_{k}"] = statistics.fmean(v)
    metrics["cells_missing"] = float(len(missing))
    metrics["apath_load_errors"] = float(len(load_errors))
    state = {"hardware": sorted(set(hw.values())), "missing": missing, "load_errors": load_errors,
             "effective_angular_step": {k: statistics.fmean(v) for k, v in alloc.items() if "/all@" in k},
             "weight_matrix_norm": end_norms}  # fmt: skip
    print(json.dumps({"metrics": metrics, "state": {k: v for k, v in state.items() if k != "weight_matrix_norm"}},
                     indent=1, sort_keys=True), flush=True)  # fmt: skip
    if not full1 and not full_all:
        print("no seed has all four cells: nothing to report", file=sys.stderr)
        sys.exit(1)
    write_result(metrics, state, "", {"pairs": pairs, "tags": tags})


# ------------------------------------------------------------------ check


def check() -> None:
    """CPU code check, no training: pytest test_hyb.py (each group's trajectory bitwise its carrier's; ``same``
    bitwise the carrier); the d512 cells' configs as the arms build them (hyb-a = the WN control but hyb_group2 and
    the bar's aux decay; hyb-b = the bar but hyb_group2; bar and control differ only in carrier fields, so WN's
    group-2 settings are the bar config's too); the d512 masks (group-1 leaves the same in both carriers, each hybrid
    with its matrix carrier's mask, group-2 labels identical)."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, ladder_label, run_dir, store, tld_start

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "-n", "0", "experiments/belay_loop/test_hyb.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}

    def build(cell):
        c = CELLS[cell]
        lab, ext = ladder_label(c["variant"], c["lr_mult"], c["matrix_wd"], c["aux_wd"], STEPS, 1.0, None, 1.0, 1.0,
                                c["r0_mult"], None, mc_init_mult=c["mc_init_mult"])  # fmt: skip
        config, _ = build_config(c["variant"], 4, STEPS, f"checkhyb-{lab}", f"{store()}/checkhyb/{lab}", RUNG,
                                 ext + ("angle_path=log",))  # fmt: skip
        return config

    cfg = {cell: build(cell) for cell in CELLS}

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a.optimizer) if getattr(a.optimizer, f.name) != getattr(b.optimizer, f.name)}

    carrier_fields = {"muonw", "muonc", "muonw_lr_mult", "muonw_matrix_weight_decay", "muonw_aux_weight_decay",
                      "muonw_init_mult", "radial_muonh", "radial_r0_mult"}  # fmt: skip
    d_bc = differs(cfg["bar"], cfg["control"])
    checks["bar_vs_control_only_carrier_fields"] = d_bc <= carrier_fields
    checks["hyb-a_is_control_plus_hyb_and_bar_aux_decay"] = differs(cfg["hyb-a"], cfg["control"]) == {
        "hyb_group2", "muonw_aux_weight_decay"}
    checks["hyb-a_aux_decay_is_bar's"] = cfg["hyb-a"].optimizer.muonw_aux_weight_decay == cfg["bar"].optimizer.muonw_aux_weight_decay
    checks["hyb-b_is_bar_plus_hyb"] = differs(cfg["hyb-b"], cfg["bar"]) == {"hyb_group2"}
    b, w = cfg["bar"].optimizer, cfg["control"].optimizer
    checks["bar_is_frozen_bar"] = (b.muonw and b.muonc and b.muonw_lr_mult == 1.0 and b.muonw_matrix_weight_decay == 0.2
                                   and b.muonw_aux_weight_decay == 0.05 and abs(b.muonw_init_mult - R0) < 1e-12
                                   and b.anneal_on and b.matrix_anneal_start == tld_start(STEPS))  # fmt: skip
    checks["control_is_nonsi_tld_x2.83"] = (w.radial_muonh == "nonsi" and abs(w.radial_r0_mult - R0) < 1e-12
                                            and w.anneal_on and w.matrix_anneal_start == tld_start(STEPS))  # fmt: skip
    checks["hyb_flags"] = (cfg["hyb-a"].optimizer.hyb_group2 == "swap" and cfg["hyb-b"].optimizer.hyb_group2 == "swap"
                           and b.hyb_group2 is None and w.hyb_group2 is None)  # fmt: skip
    ref = cfg["control"]
    checks["same_model_steps_batch_seed_data"] = all(
        c.model == ref.model
        and c.trainer.trainer.num_train_steps == STEPS
        and c.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
        and c.trainer.trainer.seed == ref.trainer.trainer.seed
        and sorted(c.data.components) == sorted(ref.data.components)
        for c in cfg.values()
    )
    # d512 masks (eval_shape, no init)
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import HYB_MATRIX_LABELS
    from experiments.grug.fast_track.angle_path_io import PATH_LABELS

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(ref.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))

    def labels(c):
        mask = c.optimizer.create_mask(params)
        return {jax.tree_util.keystr(p): lab for p, lab in jax.tree_util.tree_flatten_with_path(mask)[0]}

    lab = {cell: labels(c) for cell, c in cfg.items()}
    g1 = {cell: {k for k, v in m.items() if v in HYB_MATRIX_LABELS} for cell, m in lab.items()}
    keys = set(lab["control"])
    checks["group1_labels_are_angle_path_labels"] = set(HYB_MATRIX_LABELS) == set(PATH_LABELS)
    checks["d512_group1_same_leaves_both_carriers"] = g1["bar"] == g1["control"] and len(g1["bar"]) > 0
    checks["d512_group2_labels_identical"] = all(lab["bar"][k] == lab["control"][k] for k in keys - g1["control"])
    checks["d512_hybrids_keep_matrix_carrier_mask"] = lab["hyb-a"] == lab["control"] and lab["hyb-b"] == lab["bar"]
    group2 = sorted({lab["control"][k] for k in keys - g1["control"]})
    tags = cell_tags()
    checks["tags_distinct"] = len({t for d in tags.values() for t in d.values()}) == len(CELLS) * len(SEEDS)
    ok = proc.returncode == 0 and failed == 0 and passed >= 3 and all(checks.values())
    metrics = {"hyb_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), "d512_group1_leaves": float(len(g1["control"])),
               "d512_group2_leaves": float(len(keys - g1["control"])),
               **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({
        "metrics": metrics, "state": {"tags": tags, "group2_labels": group2, "bar_vs_control_fields": sorted(d_bc)},
        "cost": 0.0, "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    print(f"hyb check: pytest {passed} passed {failed} failed (exit {proc.returncode}); d512 group 1 "
          f"{len(g1['control'])} leaves, group 2 {len(keys - g1['control'])} leaves ({group2}); bar vs control "
          f"fields {sorted(d_bc)}; failed checks {[k for k, v in checks.items() if not v]}: {'PASS' if ok else 'FAIL'}",
          flush=True)  # fmt: skip
    if not ok:
        raise SystemExit("hyb check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": main_read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
