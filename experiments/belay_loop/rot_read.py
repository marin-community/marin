# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node rot (t0074): is rotation per step, not matrix size, the variable MuonC and nonsi share? Read-only.

No run logged its rotation: the recipe's watch logs only ``params/norm/<leaf>`` and ``grad/norm/<leaf>`` per slice
every 10 steps (watch targets grads+params; no ``updates``). So the per-step angle is DERIVED per slice from the
logged |W_s(t)|, each cell's own optimizer schedules (built from its exact config by speedrun_arm.build_config) and
the update rule in experiments/grug/fast_track/optimizer.py:

  nonsi / MuonH (sphere step W <- normalize(W - eta |W| U/|U|) |W|):  theta_s(t) = arctan(eta(t))
      eta = radial_lr_mult x the (tl-d annealed) MuonH schedule (x KDA_BETA_LR_MULT on kda_beta). Data-independent;
      exact for U orthogonal to W, at most eta otherwise. The learned radius changes size, not direction.
  MuonC (W <- W - eta (O + lambda_t W)): theta_s(t) = eta(t) |O_s| / |W_s(t)|
      eta = muonw_lr_mult x the annealed MuonH schedule (x KDA mult); the decay is radial and does not rotate.
      |O_s| = kappa(fan_in, fan_out) x muon_update_norm(slice)  (law_ball's exact-orthogonal norm,
      sqrt(n k max(1, fan_out/fan_in))), kappa = |NS(X)|_F / sqrt(k) for the recipe's own Newton-Schulz
      (coefficient type, steps, eps from the config) on a Gaussian X of that shape (primary) and on a 1/i power-law
      spectrum (secondary). U's radial part is counted as rotation (an upper bound; sin(O, W) taken as 1).
So MuonC-vs-MuonC ratios are exact up to the slices' |O| being equal across cells; MuonC-vs-nonsi levels carry
kappa's uncertainty, reported as kappa_cross (the kappa at which MuonC lambda 0.2 and nonsi have equal mid angle).

Slices: Muon-group families (in the run's ``hidden/norm``), one slice per logged key at the family's shallowest index
depth (drops the doubled shared-MLP per-expert keys, as sns eba1d8566). Windows: early 5-15%, mid 30-60%, anneal
80-100% of steps; per slice the mean angle over the window's logged steps; per run the median over slices.
End size: final per-slice |W| over MuonC lambda 0.2 + tl-d's (same protocol, same seed), median over slices (sns).

Fits (fixed before reading): per protocol, both families pooled, loss = a + b x + c x^2 with x = log(mid rotation)
or log(end size); per-(cell, seed) points; residual sd = sqrt(SSR / (n - 3)). Primary sets: the tl-d-scheduled cells
(ladder: MuonC + tl-d lambda 0.1-0.4 and nonsi + tl-d, seeds 1-2; speedrun: every bmt/bm8 MuonC + tl-d cell and
every bsn/bnt/bnr nonsi + tl-d cell, seeds 0-2). Also: linear fits, cell-mean fits (speedrun losses over seeds 0-5),
all cells incl. unscheduled ones, and the out-of-family residual of nonsi under a MuonC-only quadratic.
"Equal mid rotation" (bmt's refutation test) means a ratio within [0.95, 1.05].
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = "understanding-sam/research-loop-belay-wn"
CELLS_FILE = Path(__file__).with_name("rot_cells.json")
EVAL_KEY = "eval/paloma/macro_loss"
TRAIN_KEY = "train/loss"
LAYER = re.compile(r"[./](\d+)(?=[./]|$)")
WINDOWS = {"early": (0.05, 0.15), "mid": (0.30, 0.60), "anneal": (0.80, 1.0001)}
CHUNK = 120
REF = {"speedrun": "muonc-tld_lam0.2_lr1", "ladder": "muonc-tld_lam0.2_lr1"}
EQUAL_BAND = 0.05
MUON_LABELS = {"muonh", "muonh_radial", "kda_beta", "kda_beta_radial"}


def log(msg: str) -> None:
    print(f"[rot_read {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/rot"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def progress(fraction: float, **metrics) -> None:
    with open(run_dir() / "progress.jsonl", "a") as f:
        f.write(json.dumps({"fraction": round(fraction, 4), "metrics": metrics}) + "\n")


def canonical(name: str) -> str:
    """Leaf or W&B key name -> family: '/' as '.', layer indices and the 'stacked' segment dropped (tdc/sns)."""
    name = LAYER.sub("", name.replace("/", "."))
    return ".".join(t for t in name.split(".") if t and t != "stacked")


def depth(name: str) -> int:
    return len(LAYER.findall(name.replace("/", ".")))


def as_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------- schedules, shapes, labels, kappa (the code's own)


def cell_config(cell: dict):
    from experiments.belay_loop import speedrun_arm as sa

    os.environ.setdefault("MARIN_PREFIX", sa.DATA_PREFIX)
    os.environ.setdefault("LOOP_GCS_DIR", "/tmp/rot-store")
    _, extra = sa.ladder_label(cell["variant"], cell["lr_mult"], cell["matrix_wd"], cell["aux_wd"], cell["steps"],
                               radial_lr_mult=cell["radial_lr_mult"], rho_lr_mult=cell["rho_lr_mult"],
                               r0_mult=cell["r0_mult"])  # fmt: skip
    config, _ = sa.build_config(cell["variant"], cell["seed"], cell["steps"], f"rot-{cell['label']}",
                                f"{sa.store()}/rot", "d512", extra)  # fmt: skip
    return config


def schedule_of(cell: dict) -> dict:
    """Per-step matrix step eta(t) (muonh group) and its family's angle rule, from the cell's own built config."""
    from experiments.grug.fast_track.optimizer import KDA_BETA_LR_MULT, power_anneal_schedule

    config = cell_config(cell)
    opt = config.optimizer
    steps = cell["steps"]
    base = opt.muonh_schedule(steps)
    peak = float(opt.learning_rate)
    angle = power_anneal_schedule(base, peak, opt.matrix_anneal_power, int(opt.matrix_anneal_start),
                                  opt.matrix_anneal_continuous)  # fmt: skip
    a = np.array([float(angle(int(t))) for t in range(steps + 1)])
    if opt.muonw:
        if not opt.muonc:
            raise RuntimeError(f"{cell['label']}: MuonW (not MuonC) is not a cell of this read")
        eta, rule = a * float(opt.muonw_lr_mult), "muonc"
    else:
        eta, rule = a * float(opt.radial_lr_mult), "sphere"
    expect = {"muonc": "muonc", "nonsi": "sphere", "muonh": "sphere"}[cell["family"]]
    if rule != expect:
        raise RuntimeError(f"{cell['label']}: built optimizer rule {rule}, expected {expect}")
    if cell["family"] == "nonsi" and opt.radial_muonh != "nonsi":
        raise RuntimeError(f"{cell['label']}: radial_muonh={opt.radial_muonh}")
    return {"eta": eta, "rule": rule, "kda_mult": float(KDA_BETA_LR_MULT), "peak": peak,
            "anneal_start": int(opt.matrix_anneal_start), "anneal_power": float(opt.matrix_anneal_power),
            "ns": (opt.coefficient_type, int(opt.backend_steps), float(opt.muon_epsilon)),
            "lambda": float(opt.muonw_matrix_weight_decay) if opt.muonw else None, "config": config}  # fmt: skip


def model_leaves(config, opt) -> tuple[dict, dict]:
    """family -> leaf shape, family -> optimizer label (create_mask on the abstract d512 model, as tdc)."""
    import equinox as eqx
    import jax
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(config.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    fam_shape: dict[str, set] = {}
    fam_label: dict[str, set] = {}
    for name, leaf, lab in zip(jax.tree.leaves(leaf_key_paths(params)), jax.tree.leaves(params),
                               jax.tree.leaves(opt.create_mask(params)), strict=True):  # fmt: skip
        fam = canonical(str(name))
        fam_shape.setdefault(fam, set()).add(tuple(int(d) for d in leaf.shape))
        fam_label.setdefault(fam, set()).add(str(lab))
    return fam_shape, fam_label


def kappa_table(shapes: set, ns: tuple) -> dict:
    """kappa(fan_in, fan_out) = |NS(X)|_F / sqrt(min) for the recipe's Newton-Schulz, Gaussian and 1/i spectra."""
    import jax
    import jax.numpy as jnp

    from experiments.grug.fast_track.grugmuon_stacked import _zeropower_via_newtonschulz_replicated

    coeff, steps, eps = ns
    out = {}
    rng = np.random.default_rng(0)
    for fi, fo in sorted(shapes):
        k = min(fi, fo)
        g = rng.standard_normal((fi, fo)).astype(np.float32)
        u, _, vt = np.linalg.svd(g, full_matrices=False)
        p = (u * (1.0 / np.arange(1, k + 1))) @ vt
        vals = {}
        for name, x in (("gauss", g), ("powerlaw", p)):
            y = _zeropower_via_newtonschulz_replicated(jnp.asarray(x), steps, eps, coeff)
            vals[name] = float(jnp.sqrt(jnp.sum(jnp.square(y.astype(jnp.float32))))) / math.sqrt(k)
        out[(fi, fo)] = vals
        jax.clear_caches()
    return out


# ---------------------------------------------------------------- W&B history (tdc's lineage stitching)


def attempts(api, run_id: str) -> list:
    final = api.run(f"{PROJECT}/{run_id}")
    rid = run_id.split("-")[1]
    found = [r for r in api.runs(PROJECT, filters={"name": {"$regex": f"^bs-{rid}-"}}) if r.display_name == final.display_name]
    if final.id not in {r.id for r in found}:
        found.append(final)
    found.sort(key=lambda r: r.created_at)
    return found


def history_one(run, keys: list[str]) -> dict:
    out: dict[str, dict[int, float]] = {}
    for i in range(0, len(keys), CHUNK):
        chunk = keys[i : i + CHUNK]
        for row in run.scan_history(keys=["_step", *chunk], page_size=4000):
            step = row.get("_step")
            if step is None:
                continue
            for k in chunk:
                v = as_float(row.get(k))
                if v is not None:
                    out.setdefault(k, {})[int(step)] = v
    tr: dict[int, float] = {}
    for row in run.scan_history(keys=["_step", TRAIN_KEY], page_size=4000):
        v = as_float(row.get(TRAIN_KEY))
        if v is not None and row.get("_step") is not None:
            tr[int(row["_step"])] = v
    out[TRAIN_KEY] = tr
    return out


def read_run(api, cell: dict) -> dict:
    final = api.run(f"{PROJECT}/{cell['wandb']}")
    summ = dict(final.summary.items())
    hidden = {canonical(k.removeprefix("hidden/norm/")) for k in summ if isinstance(k, str) and k.startswith("hidden/norm/")}
    if not hidden:
        raise RuntimeError(f"{cell['wandb']}: no hidden/norm keys in the summary")
    pkeys = [k for k in summ if isinstance(k, str) and k.startswith("params/norm/")
             and canonical(k.removeprefix("params/norm/")) in hidden]  # fmt: skip
    mind: dict[str, int] = {}
    for k in pkeys:
        f = canonical(k.removeprefix("params/norm/"))
        mind[f] = min(mind.get(f, 99), depth(k.removeprefix("params/norm/")))
    keys = sorted(k for k in pkeys if depth(k.removeprefix("params/norm/")) == mind[canonical(k.removeprefix("params/norm/"))])
    hist: dict[str, dict[int, float]] = {}
    frontier = None
    runs = attempts(api, cell["wandb"])
    for run in reversed(runs):
        if frontier is not None and frontier <= 0:
            break
        part = history_one(run, keys)
        train = part.get(TRAIN_KEY) or {}
        if not train:
            continue
        for k, rows in part.items():
            keep = rows if frontier is None else {s: v for s, v in rows.items() if s < frontier}
            hist.setdefault(k, {}).update(keep)
        frontier = min(train) if frontier is None else min(frontier, min(train))
    train = hist.get(TRAIN_KEY) or {}
    steps = cell["steps"]
    if not train or max(train) < 0.99 * steps - 1 or min(train) > 10:
        raise RuntimeError(f"{cell['ledger']} {cell['wandb']}: train loss steps {min(train, default=None)}.."
                           f"{max(train, default=None)} of {steps}")  # fmt: skip
    slices = {k.removeprefix("params/norm/"): hist[k] for k in keys if hist.get(k)}
    if len(slices) < len(keys):
        raise RuntimeError(f"{cell['ledger']}: {len(keys) - len(slices)} of {len(keys)} slice keys have no history")
    log(f"{cell['ledger']} {cell['label']} s{cell['seed']}: {len(runs)} attempt(s), {len(slices)} slices, "
        f"{len(next(iter(slices.values())))} rows")  # fmt: skip
    return {"slices": slices, "loss": as_float(summ.get(EVAL_KEY)), "hidden": sorted(hidden)}


# ---------------------------------------------------------------- the analysis


def slice_unorm(name: str, fam_shape: dict, n_keys: dict, kappa: dict, which: str) -> float | None:
    fam = canonical(name)
    shapes = fam_shape.get(fam)
    if not shapes or len(shapes) != 1:
        return None
    shape = next(iter(shapes))
    fi, fo = shape[-2], shape[-1]
    lead = 1
    for d in shape[:-2]:
        lead *= d
    n = lead / n_keys[fam]
    return kappa[(fi, fo)][which] * math.sqrt(n * min(fi, fo) * max(1.0, fo / fi))


def angles(cell, data, sched, fam_shape, fam_label, kappa, which="gauss") -> dict:
    """Per-slice window means of the derived angle, the final |W|, and the per-slice integrated angle."""
    steps = cell["steps"]
    eta = sched["eta"]
    n_keys: dict[str, int] = {}
    for name in data["slices"]:
        n_keys[canonical(name)] = n_keys.get(canonical(name), 0) + 1
    out = {"win": {w: {} for w in WINDOWS}, "final": {}, "total": {}, "skipped": []}
    for name, ser in data["slices"].items():
        fam = canonical(name)
        labs = fam_label.get(fam, set())
        if not labs or not labs <= MUON_LABELS:
            out["skipped"].append(name)  # not a Muon matrix under this cell's own mask
            continue
        mult = sched["kda_mult"] if any(lab.startswith("kda_beta") for lab in labs) else 1.0
        ts = np.array(sorted(ser))
        w = np.array([ser[t] for t in ts])
        e = eta[np.minimum(ts, steps)] * mult
        if sched["rule"] == "sphere":
            th = np.arctan(e)
        else:
            u = slice_unorm(name, fam_shape, n_keys, kappa, which)
            if u is None:
                out["skipped"].append(name)
                continue
            th = e * u / np.maximum(w, 1e-30)
        for wname, (f0, f1) in WINDOWS.items():
            m = (ts >= f0 * steps) & (ts < f1 * steps)
            if m.any():
                out["win"][wname][name] = float(th[m].mean())
        out["final"][name] = float(w[-1])
        dt = np.diff(np.append(ts, steps))  # each logged value stands for the steps up to the next log
        out["total"][name] = float((th * dt).sum())
    return out


def frozen_family(fam: str, fam_label: dict) -> bool:
    return fam_label.get(fam) in ({"muonh"}, {"kda_beta"})


def qfit(xs, ys, deg):
    xs, ys = np.asarray(xs), np.asarray(ys)
    n = len(xs)
    if n <= deg + 1:
        return None
    coef = np.polyfit(xs, ys, deg)
    res = ys - np.polyval(coef, xs)
    return {"coef": coef.tolist(), "sd": float(math.sqrt((res**2).sum() / (n - deg - 1))), "n": n,
            "r2": float(1 - (res**2).sum() / ((ys - ys.mean()) ** 2).sum())}  # fmt: skip


def main(check: bool) -> None:
    import wandb

    cells = json.loads(CELLS_FILE.read_text())
    readable = [c for c in cells if c["use"] == "read"]
    if check:
        readable = [c for c in readable if (c["proto"], c["seed"]) in (("speedrun", 0), ("ladder", 1))
                    and c["label"] in ("muonc-tld_lam0.2_lr1", "nonsi-tld_lr1_rho1_r0x1")]  # fmt: skip
    api = wandb.Api(timeout=180)

    # schedules (one per distinct setting), shapes, labels and kappa
    scheds: dict[tuple, dict] = {}
    for c in readable:
        key = (c["variant"], c["lr_mult"], c["matrix_wd"], c["radial_lr_mult"], c["rho_lr_mult"], c["r0_mult"], c["steps"])
        if key not in scheds:
            scheds[key] = schedule_of(c)
            s = scheds[key]
            log(f"schedule {c['label']} n{c['steps']}: rule {s['rule']} peak {s['peak']:.5g} eta(0.45) "
                f"{s['eta'][int(0.45 * c['steps'])]:.5g} eta(end) {s['eta'][-1]:.4g} anneal {s['anneal_start']}/"
                f"{s['anneal_power']} ns {s['ns']}")  # fmt: skip
        c["_sched"] = key
    any_nonsi = next(scheds[c["_sched"]] for c in readable if c["family"] == "nonsi")
    any_muonc = next(scheds[c["_sched"]] for c in readable if c["family"] == "muonc")
    fam_shape, fam_label = model_leaves(any_nonsi["config"], any_nonsi["config"].optimizer)
    _, fam_label_c = model_leaves(any_muonc["config"], any_muonc["config"].optimizer)
    progress(0.05)

    errors: list[str] = []
    datas: dict[str, dict] = {}

    def one(c):
        try:
            return c["ledger"], read_run(api, c), None
        except Exception as exc:  # noqa: BLE001
            return c["ledger"], None, f"{c['ledger']} {c['label']} s{c['seed']}: {exc!r}"

    with ThreadPoolExecutor(max_workers=int(os.environ.get("ROT_THREADS", "8"))) as pool:
        for i, (rid, d, err) in enumerate(pool.map(one, readable)):
            if err:
                errors.append(err)
                log(f"READ ERROR {err}")
            else:
                datas[rid] = d
            progress(0.05 + 0.75 * (i + 1) / len(readable))
    if not datas:
        raise RuntimeError(f"no run read: {errors}")

    # families and their shapes, as logged
    logged_fams = sorted({canonical(n) for d in datas.values() for n in d["slices"]})
    ambiguous = [f for f in logged_fams if len(fam_shape.get(f, ())) != 1]
    shape_pairs = {(next(iter(fam_shape[f]))[-2], next(iter(fam_shape[f]))[-1]) for f in logged_fams if f not in ambiguous}
    kappa = kappa_table(shape_pairs, any_muonc["ns"])
    log(f"{len(logged_fams)} logged Muon families; no unique model shape for {ambiguous}")
    log(f"kappa (gauss / powerlaw): {json.dumps({f'{a}x{b}': v for (a, b), v in sorted(kappa.items())})}")
    strip = lambda labs: {lab.removesuffix("_radial") for lab in labs}  # noqa: E731
    label_mismatch = [f for f in logged_fams if strip(fam_label.get(f, set())) != strip(fam_label_c.get(f, set()))]
    labels_of = {"sphere": fam_label, "muonc": fam_label_c}
    progress(0.85)

    if check:
        for c in readable:
            d = datas.get(c["ledger"])
            if d:
                a = angles(c, d, scheds[c["_sched"]], fam_shape, labels_of[scheds[c["_sched"]]["rule"]], kappa)
                mids = list(a["win"]["mid"].values())
                log(f"CHECK {c['label']} {c['proto']} s{c['seed']}: mid angle median {statistics.median(mids):.5g} "
                    f"over {len(mids)} slices, skipped {a['skipped']}")  # fmt: skip
        log(f"CHECK labels nonsi: {json.dumps({f: sorted(fam_label.get(f, [])) for f in logged_fams})}")
        log(f"CHECK labels MuonC: {json.dumps({f: sorted(fam_label_c.get(f, [])) for f in logged_fams})}")
        log(f"CHECK label mismatches MuonC vs nonsi: {label_mismatch}")
        log(f"CHECK shapes: {json.dumps({f: sorted(fam_shape.get(f, [])) for f in logged_fams})}")
        ok = len(datas) == len(readable) and not ambiguous
        (run_dir() / "result.json").write_text(json.dumps({"metrics": {"check_ok": float(ok), "read_errors": float(len(errors))},
                                                           "state": {}, "cost": 0.02,
                                                           "tracking_url": f"https://wandb.ai/{PROJECT}"}))  # fmt: skip
        sys.exit(0 if ok else 3)

    # ---- per run summaries
    metrics: dict = {"read_errors": float(len(errors)), "n_runs_read": float(len(datas))}
    state: dict = {"read_errors": errors, "ambiguous_families": ambiguous, "label_mismatch": label_mismatch,
                   "kappa": {f"{a}x{b}": v for (a, b), v in sorted(kappa.items())}}  # fmt: skip
    per: dict[str, dict] = {}  # ledger -> numbers
    for c in readable:
        d = datas.get(c["ledger"])
        if not d:
            continue
        rec = {}
        for which in ("gauss", "powerlaw"):
            a = angles(c, d, scheds[c["_sched"]], fam_shape, labels_of[scheds[c["_sched"]]["rule"]], kappa, which)
            for wname in WINDOWS:
                for sset in ("all", "learned"):
                    vals = [v for n, v in a["win"][wname].items() if sset == "all" or not frozen_family(canonical(n), fam_label)]
                    rec[f"{which}/{wname}/{sset}"] = statistics.median(vals) if vals else None
            rec[f"{which}/total/all"] = statistics.median(a["total"].values())
            if which == "gauss":
                rec["final"], rec["skipped"] = a["final"], a["skipped"]
                rec["mid_per_family"] = {}
                for n, v in a["win"]["mid"].items():
                    rec["mid_per_family"].setdefault(canonical(n), []).append(v)
        per[c["ledger"]] = rec

    # end size relative to the reference (MuonC lambda 0.2 + tl-d, same protocol and seed)
    refs = {(c["proto"], c["seed"]): c["ledger"] for c in readable if c["label"] == REF[c["proto"]]}
    for c in readable:
        if c["ledger"] not in per:
            continue
        ref = refs.get((c["proto"], c["seed"]))
        if ref is None or ref not in per:
            continue
        rf, fn = per[ref]["final"], per[c["ledger"]]["final"]
        for sset in ("all", "learned"):
            rs = [fn[n] / rf[n] for n in fn if n in rf and rf[n] > 0
                  and (sset == "all" or not frozen_family(canonical(n), fam_label))]  # fmt: skip
            per[c["ledger"]][f"size/{sset}"] = statistics.median(rs) if rs else None

    # ---- per-cell tables
    def cell_rows(proto):
        return [c for c in readable if c["proto"] == proto and c["ledger"] in per and per[c["ledger"]].get("size/all")]

    for c in readable:
        p = per.get(c["ledger"])
        if not p:
            continue
        tag = f"{c['proto']}/{c['label']}/s{c['seed']}"
        for k in ("gauss/early/all", "gauss/mid/all", "gauss/anneal/all", "gauss/mid/learned", "powerlaw/mid/all",
                  "gauss/total/all", "size/all", "size/learned"):  # fmt: skip
            if p.get(k) is not None:
                state[f"run/{tag}/{k}"] = p[k]
        state[f"run/{tag}/loss"] = c["loss"]
        if p["skipped"]:
            state[f"run/{tag}/skipped_slices"] = p["skipped"]

    def cell_mean(proto, label, key, seeds=None):
        xs = [per[c["ledger"]].get(key) for c in readable if c["proto"] == proto and c["label"] == label
              and c["ledger"] in per and (seeds is None or c["seed"] in seeds)]  # fmt: skip
        xs = [x for x in xs if x is not None]
        return statistics.fmean(xs) if xs else None

    def loss_mean(proto, label, seeds):
        xs = [c["loss"] for c in cells if c["proto"] == proto and c["label"] == label and c["seed"] in seeds]
        return statistics.fmean(xs) if xs else None

    labels = {proto: sorted({c["label"] for c in readable if c["proto"] == proto}) for proto in ("speedrun", "ladder")}
    for proto, labs in labels.items():
        seeds = (0, 1, 2) if proto == "speedrun" else (1, 2)
        for lab in labs:
            for k in ("gauss/early/all", "gauss/mid/all", "gauss/anneal/all", "powerlaw/mid/all", "gauss/mid/learned",
                      "gauss/total/all", "size/all", "size/learned"):  # fmt: skip
                v = cell_mean(proto, lab, k, seeds)
                if v is not None:
                    metrics[f"cell/{proto}/{lab}/{k}"] = v
            lm = loss_mean(proto, lab, seeds)
            if lm is not None:
                metrics[f"cell/{proto}/{lab}/loss_mean"] = lm
            if proto == "speedrun":
                l6 = loss_mean(proto, lab, (0, 1, 2, 3, 4, 5))
                if l6 is not None:
                    metrics[f"cell/{proto}/{lab}/loss_mean_s0_5"] = l6

    # ---- the node's specific reads
    def ratio(proto, a, b, key="gauss/mid/all"):
        x, y = metrics.get(f"cell/{proto}/{a}/{key}"), metrics.get(f"cell/{proto}/{b}/{key}")
        return x / y if x and y else None

    NS1 = "nonsi-tld_lr1_rho1_r0x1"
    for proto in ("ladder", "speedrun"):
        for which in ("gauss", "powerlaw"):
            key = f"{which}/mid/all"
            sfx = "" if which == "gauss" else "/powerlaw"
            metrics[f"{proto}_mid_rot_nonsi_over_muonc_l02{sfx}"] = ratio(proto, NS1, "muonc-tld_lam0.2_lr1", key)
            metrics[f"{proto}_mid_rot_nonsi_over_muonc_l04{sfx}"] = ratio(proto, NS1, "muonc-tld_lam0.4_lr1", key)
            metrics[f"{proto}_mid_rot_muonc_l04_over_l02{sfx}"] = ratio(proto, "muonc-tld_lam0.4_lr1", "muonc-tld_lam0.2_lr1", key)
        # kappa at which MuonC lambda 0.2 and nonsi have equal mid angle (MuonC's angle is linear in kappa)
        r = metrics[f"{proto}_mid_rot_nonsi_over_muonc_l02"]
        kg = statistics.median(v["gauss"] for v in kappa.values())
        metrics[f"{proto}_kappa_cross_l02"] = r * kg if r else None
        r4 = metrics[f"{proto}_mid_rot_nonsi_over_muonc_l04"]
        metrics[f"{proto}_kappa_cross_l04"] = r4 * kg if r4 else None
    metrics["kappa_gauss_median"] = statistics.median(v["gauss"] for v in kappa.values())
    metrics["kappa_powerlaw_median"] = statistics.median(v["powerlaw"] for v in kappa.values())
    metrics["speedrun_mid_rot_l01lr2_over_l02lr1"] = ratio("speedrun", "muonc-tld_lam0.1_lr2", "muonc-tld_lam0.2_lr1")
    for w in ("early", "anneal"):
        metrics[f"speedrun_{w}_rot_l01lr2_over_l02lr1"] = ratio("speedrun", "muonc-tld_lam0.1_lr2", "muonc-tld_lam0.2_lr1",
                                                                  f"gauss/{w}/all")  # fmt: skip
    metrics["speedrun_loss_l01lr2_minus_l02lr1"] = (metrics["cell/speedrun/muonc-tld_lam0.1_lr2/loss_mean"]
                                                    - metrics["cell/speedrun/muonc-tld_lam0.2_lr1/loss_mean"])  # fmt: skip

    # ---- fits
    def fit_sets(proto):
        rows = cell_rows(proto)
        sched_cells = [c for c in rows if c["variant"] in ("muonc-tld", "nonsi-tld") and not c["label"].endswith("_repeat")]
        all_cells = [c for c in rows if not c["label"].endswith("_repeat") and c["family"] in ("muonc", "nonsi")]
        return {"primary": sched_cells, "all": all_cells}

    fits: dict = {}
    for proto in ("ladder", "speedrun"):
        seeds = (0, 1, 2) if proto == "speedrun" else (1, 2)
        for sname, rows in fit_sets(proto).items():
            for var, key in (("rot", "gauss/mid/all"), ("rot_powerlaw", "powerlaw/mid/all"), ("size", "size/all"),
                             ("size_learned", "size/learned"), ("rot_anneal", "gauss/anneal/all"),
                             ("rot_total", "gauss/total/all"), ("rot_early", "gauss/early/all")):  # fmt: skip
                pts = [(math.log(per[c["ledger"]][key]), c["loss"]) for c in rows if per[c["ledger"]].get(key)]
                for deg, dname in ((2, "quad"), (1, "lin")):
                    f = qfit([p[0] for p in pts], [p[1] for p in pts], deg)
                    if f:
                        fits[f"{proto}/{sname}/{var}/{dname}/points"] = f
                # cell means (speedrun: loss over seeds 0-5; x over seeds 0-2)
                labs = sorted({c["label"] for c in rows})
                cm = []
                for lab in labs:
                    x = cell_mean(proto, lab, key, seeds)
                    y = loss_mean(proto, lab, (0, 1, 2, 3, 4, 5) if proto == "speedrun" else seeds)
                    if x and y is not None:
                        cm.append((math.log(x), y))
                for deg, dname in ((2, "quad"), (1, "lin")):
                    f = qfit([p[0] for p in cm], [p[1] for p in cm], deg)
                    if f:
                        fits[f"{proto}/{sname}/{var}/{dname}/cellmean"] = f
                # out-of-family: MuonC-only quadratic, nonsi cells' residuals
                mc = [(math.log(per[c["ledger"]][key]), c["loss"]) for c in rows if c["family"] == "muonc" and per[c["ledger"]].get(key)]
                ns = [(math.log(per[c["ledger"]][key]), c["loss"]) for c in rows if c["family"] == "nonsi" and per[c["ledger"]].get(key)]
                f = qfit([p[0] for p in mc], [p[1] for p in mc], 2)
                if f and ns:
                    res = [y - float(np.polyval(f["coef"], x)) for x, y in ns]
                    fits[f"{proto}/{sname}/{var}/nonsi_oof"] = {"rms": float(math.sqrt(statistics.fmean(r * r for r in res))),
                                                              "mean": statistics.fmean(res), "n": len(res),
                                                              "muonc_fit_sd": f["sd"]}  # fmt: skip
    state["fits"] = fits
    for k, f in fits.items():
        if "sd" in f:
            metrics[f"fit/{k}/sd"] = f["sd"]
            metrics[f"fit/{k}/r2"] = f["r2"]
        else:
            metrics[f"fit/{k}/rms"] = f["rms"]
            metrics[f"fit/{k}/mean"] = f["mean"]

    def sd_ratio(proto, sname, num, den, dname="quad", pts="points"):
        a, b = fits.get(f"{proto}/{sname}/{num}/{dname}/{pts}"), fits.get(f"{proto}/{sname}/{den}/{dname}/{pts}")
        return a["sd"] / b["sd"] if a and b and b["sd"] > 0 else None

    for proto in ("ladder", "speedrun"):
        for sname in ("primary", "all"):
            for dname in ("quad", "lin"):
                for pts in ("points", "cellmean"):
                    tag = "" if (sname, dname, pts) == ("primary", "quad", "points") else f"/{sname}/{dname}/{pts}"
                    metrics[f"{proto}_rotation_fit_residual_sd_over_size_fit{tag}"] = sd_ratio(proto, sname, "rot", "size", dname, pts)
            metrics[f"{proto}_rotation_powerlaw_fit_sd_over_size_fit/{sname}"] = sd_ratio(proto, sname, "rot_powerlaw", "size")
            metrics[f"{proto}_anneal_rotation_fit_sd_over_size_fit/{sname}"] = sd_ratio(proto, sname, "rot_anneal", "size")
            metrics[f"{proto}_total_rotation_fit_sd_over_size_fit/{sname}"] = sd_ratio(proto, sname, "rot_total", "size")

    # ---- verdicts (t0074's registered tests)
    lr = metrics["ladder_rotation_fit_residual_sd_over_size_fit"]
    n02 = metrics["ladder_mid_rot_nonsi_over_muonc_l02"]
    n04 = metrics["ladder_mid_rot_nonsi_over_muonc_l04"]
    r42 = metrics["ladder_mid_rot_muonc_l04_over_l02"]
    bm = metrics["speedrun_mid_rot_l01lr2_over_l02lr1"]
    v = {
        "ladder_nonsi_within_15pct_of_l02": bool(n02 and abs(n02 - 1) <= 0.15),
        "ladder_l04_at_least_1.3x_l02": bool(r42 and r42 >= 1.3),
        "ladder_rotation_fit_30pct_better": bool(lr is not None and lr <= 0.7),
        "refute_nonsi_within_15pct_of_l04": bool(n04 and abs(n04 - 1) <= 0.15),
        "refute_rotation_no_better_than_size": bool(lr is None or lr >= 1.0),
        "refute_bmt_equal_mid_rotation": bool(bm and abs(bm - 1) <= EQUAL_BAND),
    }
    state["verdicts"] = v
    state["verdict"] = ("refuted" if any(v[k] for k in v if k.startswith("refute")) else
                        "holds" if all(v[k] for k in v if not k.startswith("refute")) else "partial")  # fmt: skip
    # watched state variables
    for proto in ("ladder", "speedrun"):
        for lab in (NS1, "muonc-tld_lam0.2_lr1", "muonc-tld_lam0.4_lr1"):
            state[f"effective_angular_step/{proto}/{lab}/mid"] = metrics.get(f"cell/{proto}/{lab}/gauss/mid/all")
            state[f"weight_matrix_norm/{proto}/{lab}/end_over_l02"] = metrics.get(f"cell/{proto}/{lab}/size/all")
            state[f"validation_loss/{proto}/{lab}"] = metrics.get(f"cell/{proto}/{lab}/loss_mean")
        # per-family mid angle, nonsi vs MuonC lambda 0.2 (seed-mean over the first seed's run)
        for lab in (NS1, "muonc-tld_lam0.2_lr1"):
            c = next((c for c in readable if c["proto"] == proto and c["label"] == lab and c["ledger"] in per), None)
            if c:
                for fam, xs in per[c["ledger"]]["mid_per_family"].items():
                    state[f"mid_angle_per_family/{proto}/{lab}/{fam}"] = statistics.median(xs)
    log(f"verdicts {json.dumps(v)} -> {state['verdict']}")
    for k in sorted(metrics):
        if not k.startswith(("cell/", "fit/")):
            print(f"  {k} = {metrics[k]}")
    for k in sorted(metrics):
        if k.startswith("cell/") and ("/mid/all" in k or "size/all" in k or "loss_mean" in k):
            print(f"  {k} = {metrics[k]:.6g}")
    result = {"metrics": {k: v for k, v in metrics.items() if v is not None}, "state": state, "cost": 0.3,
              "tracking_url": f"https://wandb.ai/{PROJECT}"}  # fmt: skip
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, default=str))
    progress(1.0, ladder_rotation_fit_residual_sd_over_size_fit=lr)
    if errors:
        log(f"{len(errors)} read errors: {errors}")
        sys.exit(6)
    if lr is None:
        log("no ladder fit ratio: not a result")
        sys.exit(7)


if __name__ == "__main__":
    main("--check" in sys.argv)
