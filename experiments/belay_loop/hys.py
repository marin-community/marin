# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node hys (q0333): split hyb's group 2 into the output head (2h) and the fallbacks (2f: token_embed,
routers, gates, rel-pos, norm gains, AttnRes queries, the kda Adam leaves, with their decay rule). Of hyb-a's -0.0038
against the WN control at the speedrun, how much is the head rule and how much the fallback rule? Only the fallback
part can be taken by a ruling-compliant WN optimizer (rules.md:109: the head must stay norm-constrained).

The non-scale-invariant matrix slices (RADIAL_FROZEN, label ``muonh``) and every learned-radius slice are group 1 in
hyb (``HYB_MATRIX_LABELS``), so they keep WN's rule in hyb-a and in both WN-side split cells here.

Cells (d512 ladder at 3030 steps, GB200 x4, LAD_INDEX index-hys, one commit; every cell ANGLE_PATH=log):
  bar      the frozen bar, MuonC + tl-d (LR x1, matrix decay 0.2, aux decay 0.05, x2.83 start); fresh this block.
  control  WN nonsi-tld x2.83; fresh this block.
  hyb-an   WN matrices + WN's AdamH head (on its sphere) + the bar's AdamW fallbacks at aux decay 0.05.
  hyb-ah   WN matrices + WN's fallbacks + the bar's AdamW head (aux decay 0.05).
  hyb-bn   the bar's matrices + its AdamW head + WN's fallbacks.
  hyb-bh   the bar's matrices + its fallbacks + WN's AdamH head.
References from hyb2 (index-hyb2, commit fe5de69d5, same seeds and batches): bar, control, hyb-a, hyb-b. With them
the eight cells form a full 2x2x2 factorial (matrix rule x head rule x fallback rule).

Read: hyban_minus_control (the node's prediction hysp1: hyb-an minus this block's control, 8-seed mean), the same
against hyb2's control and against the two controls' mean; each split cell's fraction of hyb-a's (or hyb-b's) shift;
head x fallback additivity; the factorial's main effects and interactions; paired last-50-step train loss; the
effective logit scale (logit_mult x |W_head| x |g|) per cell; angle allocation of each split cell against its matrix
parent; the controls' reruns against hyb2.

    python -m experiments.belay_loop.hys check   (CPU: pytest test_hys.py + the d512 cells' configs and masks)
    python -m experiments.belay_loop.hys read    (LAD_INDEX = index-hys; HYS_REF_INDEX = index-hyb2)
"""

from __future__ import annotations

import json
import os
import statistics
import sys

from experiments.belay_loop import hyb as H

SEEDS = H.SEEDS
STEPS = H.STEPS
RUNG = H.RUNG
R0 = H.R0
REF_INDEX = "s3://marin-us-east-04a/kaiyuew/research-loop/index-hyb2"
_C = dict(lr_mult=1.0, matrix_wd=0.2, aux_wd=0.05, r0_mult=1.0, mc_init_mult=R0)
_W = dict(lr_mult=1.0, matrix_wd=0.1, aux_wd=0.05, r0_mult=R0, mc_init_mult=1.0)
CELLS = {
    "bar": H.CELLS["bar"],
    "control": H.CELLS["control"],
    "hyb-an": dict(variant="hyb-an", **_W),
    "hyb-ah": dict(variant="hyb-ah", **_W),
    "hyb-bn": dict(variant="hyb-bn", **_C),
    "hyb-bh": dict(variant="hyb-bh", **_C),
}
REF_CELLS = ("bar", "control", "hyb-a", "hyb-b")
# (matrix rule, head rule, fallback rule) of each factorial cell; "W" = WN's, "C" = the bar's
FACTORS = {"control": "WWW", "hyb-an": "WWC", "hyb-ah": "WCW", "hyb-a": "WCC",
           "hyb-b": "CWW", "hyb-bh": "CWC", "hyb-bn": "CCW", "bar": "CCC"}  # fmt: skip
KEEP = 2 / 3  # outcome 1: hyb-an keeps >= 2/3 of hyb-a's gain
PRED = -0.0025  # hysp1
LITTLE = -0.0013  # outcome 2: hyb-an's shift above this


def _all_cells() -> dict:
    return {**H.CELLS, **CELLS}


def label(cell: str, steps: int = STEPS) -> str:
    from experiments.belay_loop.speedrun_arm import ladder_label

    c = _all_cells()[cell]
    out, _ = ladder_label(c["variant"], c["lr_mult"], c["matrix_wd"], c["aux_wd"], steps, 1.0, None, 1.0, 1.0,
                          c["r0_mult"], None, mc_init_mult=c["mc_init_mult"], mc_init_law=False)  # fmt: skip
    return out


def cell_tags(cells, seeds=SEEDS, rung: str = RUNG, steps: int = STEPS) -> dict[str, dict[int, str]]:
    from experiments.belay_loop.htx import _nsuffix

    ns = _nsuffix(rung, steps)
    return {cell: {s: f"{rung}-{label(cell, steps)}-aplog-s{s}{ns}" for s in seeds} for cell in cells}


def ladder_args(cell: str) -> list[str]:
    c = _all_cells()[cell]
    args = ["--variant", c["variant"]]
    if c["variant"] in ("muonc-tld", "hyb-b", "hyb-bn", "hyb-bh"):
        args += ["--lr-mult", repr(c["lr_mult"]), "--matrix-wd", repr(c["matrix_wd"]), "--aux-wd", repr(c["aux_wd"]),
                 "--mc-init-mult", repr(c["mc_init_mult"])]  # fmt: skip
    elif c["variant"] in ("hyb-a", "hyb-an", "hyb-ah"):
        args += ["--aux-wd", repr(c["aux_wd"]), "--r0-mult", repr(c["r0_mult"])]
    else:
        args += ["--r0-mult", repr(c["r0_mult"])]
    return args


# ------------------------------------------------------------------ read


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def main_read() -> None:
    import numpy as np

    from experiments.belay_loop.htx import _end_family_norms, _jsonl, _train_last, family_window_ratio
    from experiments.belay_loop.lgs import scale_report
    from experiments.belay_loop.speedrun_arm import LAD_INDEX, read_json, write_result
    from experiments.grug.fast_track.angle_path_io import read_npz

    seeds = tuple(int(s) for s in os.environ.get("HYS_SEEDS", ",".join(map(str, SEEDS))).split(","))
    idx, ref_idx = LAD_INDEX, os.environ.get("HYS_REF_INDEX", REF_INDEX)
    tags = cell_tags(CELLS, seeds)
    ref_tags = cell_tags(REF_CELLS, seeds)
    loss: dict[str, dict[int, float]] = {}
    train: dict[str, dict[int, float]] = {}
    scale: dict[str, dict[str, list[float]]] = {}
    missing, ref_missing, hw, read_errors = [], [], {}, []

    def load(src_idx, by_cell, key_of, miss):
        for cell, by_seed in by_cell.items():
            for s, tag in by_seed.items():
                try:
                    e = read_json(f"{src_idx}/{tag}.json")
                except Exception as exc:  # noqa: BLE001
                    read_errors.append(f"{tag}: {exc!r}")
                    e = None
                if not e or e.get("paloma_macro_loss") is None:
                    miss.append(tag)
                    continue
                k = key_of(cell)
                loss.setdefault(k, {})[s] = float(e["paloma_macro_loss"])
                hw[tag] = str(e.get("hardware"))
                if (v := _train_last(e, int(e.get("num_steps") or STEPS))) is not None:
                    train.setdefault(k, {})[s] = v
                try:
                    for name, v in scale_report(e).items():
                        if name.startswith(("effective_logit_scale_end", "log_effective_logit_scale_mid",
                                            "effective_logit_scale_start", "head_norm_end", "final_norm_gain_end")):
                            scale.setdefault(k, {}).setdefault(name, []).append(float(v))
                except Exception as exc:  # noqa: BLE001
                    read_errors.append(f"{tag} scale: {exc!r}")

    load(idx, tags, lambda c: c, missing)
    load(ref_idx, ref_tags, lambda c: f"ref-{c}", ref_missing)
    print("missing:", missing, "ref missing:", ref_missing, "read errors:", read_errors, flush=True)
    for c in REF_CELLS:
        loss.setdefault(f"ref-{c}", {})
    for c in CELLS:
        loss.setdefault(c, {})
    # the two controls' (and bars') per-seed mean, on the seeds that have both
    for c in ("control", "bar"):
        loss[f"avg-{c}"] = {s: (loss[c][s] + loss[f"ref-{c}"][s]) / 2 for s in loss[c] if s in loss[f"ref-{c}"]}
        if c in train and f"ref-{c}" in train:
            train[f"avg-{c}"] = {s: (train[c][s] + train[f"ref-{c}"][s]) / 2 for s in train[c]
                                 if s in train[f"ref-{c}"]}  # fmt: skip

    metrics: dict = {}
    pairs: dict = {}

    def pair(name, a, b, src=None):
        src = src or loss
        p = H._paired(src.get(a, {}), src.get(b, {}), seeds)
        if "mean" in p:
            p["n_lower"] = sum(v < 0 for v in p["per_seed"].values())
            metrics[f"{name}_n_lower"] = float(p["n_lower"])
        pairs[name] = p
        H._put(metrics, name, p)
        return p

    for a, b in (("hyb-an", "control"), ("hyb-ah", "control"), ("hyb-an", "ref-control"), ("hyb-ah", "ref-control"),
                 ("hyb-an", "avg-control"), ("hyb-ah", "avg-control"), ("ref-hyb-a", "avg-control"),
                 ("ref-hyb-a", "control"), ("hyb-an", "ref-hyb-a"), ("hyb-ah", "ref-hyb-a"), ("hyb-an", "hyb-ah"),
                 ("hyb-an", "bar"), ("hyb-an", "avg-bar"), ("hyb-ah", "avg-bar"), ("control", "bar"),
                 ("hyb-bn", "bar"), ("hyb-bh", "bar"), ("hyb-bn", "avg-bar"), ("hyb-bh", "avg-bar"),
                 ("ref-hyb-b", "avg-bar"), ("hyb-bh", "ref-hyb-b"), ("hyb-bn", "ref-hyb-b"),
                 ("control", "ref-control"), ("bar", "ref-bar"), ("avg-control", "avg-bar")):  # fmt: skip
        name = f"{a.replace('-', '')}_minus_{b.replace('-', '')}"
        pair(name, a, b)
        pair("train50_" + name, a, b, train)
    for cell, d in loss.items():
        for s, v in d.items():
            metrics[f"{cell.replace('-', '')}_validation_loss_s{s}"] = v

    # fractions of hyb-a's gain (WN side) and of hyb-b's cost (C side), on the seeds with every needed cell
    def frac(num_cell, whole_cell, base):
        ss = [s for s in seeds if all(s in loss.get(c, {}) for c in (num_cell, whole_cell, base))]
        if not ss:
            return None
        whole = statistics.fmean([loss[whole_cell][s] - loss[base][s] for s in ss])
        part = statistics.fmean([loss[num_cell][s] - loss[base][s] for s in ss])
        return part / whole if abs(whole) > 1e-9 else None

    for name, (n, w, b) in {"hyban_fraction_of_hyba": ("hyb-an", "ref-hyb-a", "avg-control"),
                            "hybah_fraction_of_hyba": ("hyb-ah", "ref-hyb-a", "avg-control"),
                            "hybbn_fraction_of_hybb": ("hyb-bn", "ref-hyb-b", "avg-bar"),
                            "hybbh_fraction_of_hybb": ("hyb-bh", "ref-hyb-b", "avg-bar")}.items():  # fmt: skip
        if (v := frac(n, w, b)) is not None:
            metrics[name] = v
    # head x fallback additivity on each matrix rule: (whole swap) - (head swap) - (fallback swap), vs the base
    for name, (whole, a, b, base) in {"wn_head_x_fallback": ("ref-hyb-a", "hyb-ah", "hyb-an", "avg-control"),
                                      "c_head_x_fallback": ("ref-hyb-b", "hyb-bh", "hyb-bn", "avg-bar")}.items():
        ss = [s for s in seeds if all(s in loss.get(c, {}) for c in (whole, a, b, base))]
        if ss:
            metrics[name] = statistics.fmean([(loss[whole][s] - loss[base][s]) - (loss[a][s] - loss[base][s])
                                              - (loss[b][s] - loss[base][s]) for s in ss])  # fmt: skip
            metrics[f"{name}_n"] = float(len(ss))
    # 2x2x2 factorial (+1 = WN's rule) on the seeds with all eight cells; bar and control are the two runs' mean
    cell_src = {"control": "avg-control", "bar": "avg-bar", "hyb-a": "ref-hyb-a", "hyb-b": "ref-hyb-b",
                "hyb-an": "hyb-an", "hyb-ah": "hyb-ah", "hyb-bn": "hyb-bn", "hyb-bh": "hyb-bh"}  # fmt: skip
    full = [s for s in seeds if all(s in loss.get(src, {}) for src in cell_src.values())]
    if full:
        m = {c: statistics.fmean([loss[src][s] for s in full]) for c, src in cell_src.items()}
        sign = {c: [1 if f == "W" else -1 for f in FACTORS[c]] for c in FACTORS}
        names = {(0,): "matrix", (1,): "head", (2,): "fallback", (0, 1): "matrix_x_head",
                 (0, 2): "matrix_x_fallback", (1, 2): "head_x_fallback", (0, 1, 2): "matrix_x_head_x_fallback"}
        for idxs, nm in names.items():
            # effect = mean(+) - mean(-): what switching that rule from C's to WN's costs, averaged over the others
            val = sum(m[c] * int(np.prod([sign[c][i] for i in idxs])) for c in m) / 4
            metrics[f"factorial3_{nm}_effect"] = val
        metrics["factorial3_seeds"] = float(len(full))
        # the head and fallback effects on each matrix rule separately
        metrics["wn_matrices_head_effect"] = ((m["control"] + m["hyb-an"]) - (m["hyb-ah"] + m["hyb-a"])) / 2
        metrics["wn_matrices_fallback_effect"] = ((m["control"] + m["hyb-ah"]) - (m["hyb-an"] + m["hyb-a"])) / 2
        metrics["c_matrices_head_effect"] = ((m["hyb-b"] + m["hyb-bh"]) - (m["hyb-bn"] + m["bar"])) / 2
        metrics["c_matrices_fallback_effect"] = ((m["hyb-b"] + m["hyb-bn"]) - (m["hyb-bh"] + m["bar"])) / 2
        for c in m:
            metrics[f"cellmean_{c.replace('-', '')}"] = m[c]
    # outcome by the node's stated rules
    if "hyban_minus_control" in metrics:
        an, n_lower = metrics["hyban_minus_control"], metrics.get("hyban_minus_control_n_lower", 0.0)
        n = metrics.get("hyban_minus_control_n", 0.0)
        if an <= PRED and n_lower >= 0.75 * n:
            metrics["outcome"] = 1.0
        elif an > LITTLE and metrics.get("hybah_fraction_of_hyba", 0.0) >= 0.5:
            metrics["outcome"] = 2.0
        else:
            metrics["outcome"] = 3.0
    # effective logit scale per cell (seed mean)
    for cell, d in scale.items():
        for name, vs in d.items():
            metrics[f"{cell.replace('-', '')}_{name}"] = statistics.fmean(vs)
    # angle allocation of each split cell's matrices against its matrix parent, and end family norms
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
        for num, den in (("hyb-an", "control"), ("hyb-ah", "control"), ("hyb-bn", "bar"), ("hyb-bh", "bar"),
                         ("control", "bar")):  # fmt: skip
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
    metrics["ref_cells_missing"] = float(len(ref_missing))
    metrics["apath_load_errors"] = float(len(load_errors))
    metrics["read_errors"] = float(len(read_errors))
    state = {"hardware": sorted(set(hw.values())), "missing": missing, "ref_missing": ref_missing,
             "load_errors": load_errors, "read_errors": read_errors,
             "effective_angular_step": {k: statistics.fmean(v) for k, v in alloc.items() if "/all@" in k},
             "effective_logit_scale": {c: {k: statistics.fmean(v) for k, v in d.items()} for c, d in scale.items()},
             "weight_matrix_norm": end_norms}  # fmt: skip
    print(json.dumps({"metrics": metrics, "state": {k: v for k, v in state.items() if k != "weight_matrix_norm"}},
                     indent=1, sort_keys=True), flush=True)  # fmt: skip
    if "hyban_minus_control" not in metrics:
        print("no seed has hyb-an and this block's control: nothing to report", file=sys.stderr)
        sys.exit(1)
    write_result(metrics, state, "", {"pairs": pairs, "tags": tags, "ref_tags": ref_tags})


# ------------------------------------------------------------------ check


def check() -> None:
    """CPU code check, no training: pytest test_hys.py (each split cell's matrices, head and fallbacks bitwise their
    parents'; the WN heads on their sphere) and test_hyb.py (the existing crossover unchanged); the d512 cells'
    configs as the arms build them; the d512 masks (head part = the output_proj leaf alone, fallback part non-empty,
    each split cell with its matrix carrier's mask); distinct tags; the hyb2 reference tags as hyb.py names them."""
    import dataclasses
    import re
    import subprocess

    from experiments.belay_loop.speedrun_arm import build_config, ladder_label, run_dir, store

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "-n", "0", "experiments/belay_loop/test_hys.py", "experiments/belay_loop/test_hyb.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    print(output[-8000:])
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    checks: dict = {}

    def build(cell):
        c = _all_cells()[cell]
        lab, ext = ladder_label(c["variant"], c["lr_mult"], c["matrix_wd"], c["aux_wd"], STEPS, 1.0, None, 1.0, 1.0,
                                c["r0_mult"], None, mc_init_mult=c["mc_init_mult"])  # fmt: skip
        config, _ = build_config(c["variant"], 4, STEPS, f"checkhys-{lab}", f"{store()}/checkhys/{lab}", RUNG,
                                 ext + ("angle_path=log",))  # fmt: skip
        return config

    cfg = {cell: build(cell) for cell in (*CELLS, "hyb-a", "hyb-b")}

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a.optimizer) if getattr(a.optimizer, f.name) != getattr(b.optimizer, f.name)}

    for cell, mode in (("hyb-an", "swap_fallback"), ("hyb-ah", "swap_head")):
        checks[f"{cell}_is_hyb-a_but_mode"] = differs(cfg[cell], cfg["hyb-a"]) == {"hyb_group2"}
        checks[f"{cell}_is_control_plus_hyb_and_bar_aux_decay"] = differs(cfg[cell], cfg["control"]) == {
            "hyb_group2", "muonw_aux_weight_decay"}
        checks[f"{cell}_mode"] = cfg[cell].optimizer.hyb_group2 == mode
    for cell, mode in (("hyb-bn", "swap_fallback"), ("hyb-bh", "swap_head")):
        checks[f"{cell}_is_hyb-b_but_mode"] = differs(cfg[cell], cfg["hyb-b"]) == {"hyb_group2"}
        checks[f"{cell}_is_bar_plus_hyb"] = differs(cfg[cell], cfg["bar"]) == {"hyb_group2"}
        checks[f"{cell}_mode"] = cfg[cell].optimizer.hyb_group2 == mode
    checks["hyb-an_head_is_adamh"] = (cfg["hyb-an"].optimizer.head_law_decay is None
                                      and not cfg["hyb-an"].optimizer.learned_logit_temp)  # fmt: skip
    ref = cfg["control"]
    checks["same_model_steps_batch_seed_data"] = all(
        c.model == ref.model
        and c.trainer.trainer.num_train_steps == STEPS
        and c.trainer.trainer.train_batch_size == ref.trainer.trainer.train_batch_size
        and c.trainer.trainer.seed == ref.trainer.trainer.seed
        and sorted(c.data.components) == sorted(ref.data.components)
        for c in cfg.values()
    )
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import HYB_HEAD_LABELS, HYB_MATRIX_LABELS

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(ref.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))

    def labels(c):
        mask = c.optimizer.create_mask(params)
        return {jax.tree_util.keystr(p): lab for p, lab in jax.tree_util.tree_flatten_with_path(mask)[0]}

    lab = {cell: labels(c) for cell, c in cfg.items()}
    head = sorted(k for k, v in lab["control"].items() if v in HYB_HEAD_LABELS)
    fall = sorted(k for k, v in lab["control"].items() if v not in HYB_HEAD_LABELS and v not in HYB_MATRIX_LABELS)
    checks["d512_head_is_output_proj_alone"] = len(head) == 1 and "output_proj" in head[0].lower()
    checks["d512_fallbacks_nonempty"] = len(fall) > 0
    checks["d512_split_cells_keep_carrier_mask"] = (lab["hyb-an"] == lab["control"] == lab["hyb-ah"]
                                                    and lab["hyb-bn"] == lab["bar"] == lab["hyb-bh"])  # fmt: skip
    fall_labels = sorted({lab["control"][k] for k in fall})
    tags = cell_tags(CELLS)
    checks["tags_distinct"] = len({t for d in tags.values() for t in d.values()}) == len(CELLS) * len(SEEDS)
    checks["ref_tags_are_hyb2s"] = cell_tags(REF_CELLS) == {c: H.cell_tags()[c] for c in REF_CELLS}
    ok = proc.returncode == 0 and failed == 0 and passed >= 6 and all(checks.values())
    metrics = {"hys_check_pass": float(ok), "pytest_exit": float(proc.returncode), "passed": float(passed),
               "failed": float(failed), "d512_head_leaves": float(len(head)), "d512_fallback_leaves": float(len(fall)),
               **{f"check/{k}": float(v) for k, v in checks.items()}}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps({
        "metrics": metrics, "state": {"tags": tags, "head_leaves": head, "fallback_labels": fall_labels},
        "cost": 0.0, "tracking_url": ""}, indent=1, sort_keys=True))  # fmt: skip
    print(f"hys check: pytest {passed} passed {failed} failed (exit {proc.returncode}); d512 head {head}, fallbacks "
          f"{len(fall)} leaves ({fall_labels}); failed checks {[k for k, v in checks.items() if not v]}: "
          f"{'PASS' if ok else 'FAIL'}", flush=True)  # fmt: skip
    if not ok:
        raise SystemExit("hys check failed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"read": main_read, "check": check}[mode]()
    sys.stdout.flush()
    os._exit(0)
