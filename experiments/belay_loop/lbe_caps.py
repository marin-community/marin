# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lbe: read-only cap-attachment evidence for lbt's law-cap ball arms (revisions 331-332, 338).

For each named run, from its own saved checkpoint (no training):

  * Muon-updated leaves: the leaves the run's optimizer labels ``muonh`` / ``kda_beta`` (its ``create_mask`` on the
    abstract model, built from the law-ball config exactly as the arm built it at commit 23e20efe3).
  * capped leaves: Muon leaves whose saved optimizer state holds a law-ball cap (``LawBallState.bound``) equal to the
    closed-form cap ``kappa_mult x kappa* x |U_l|`` (kappa* = 1.6214 at d512, 1.2635 at d768), with the final |W| of
    every slice inside it (|W|/cap <= 1 + 1e-4).
  * per slice: |W|/cap, with min/median/max per family; and the lifetime count of steps on which the ball projected
    the slice back (``LawBallState.projected``), so a family that never touched its cap shows 0.

Checkpoint reading follows j0004's ckpt_norms.py (branch j0004-ckpt-norms, 07877963d): S3 credentials from the host,
manifest or OCDBT keys, stacked leaves streamed one layer at a time. A control run (no ball) can be listed with
``control``: it must show zero capped leaves, which shows the reader can tell a ball from no ball.

Usage (one or more runs):
    python -m experiments.belay_loop.lbe_caps RUN_ID:RUNG:KAPPA_MULT:SUBDIR[:control] ... [--wait-final-h H]
SUBDIR is the arm's ``$LOOP_GCS_DIR/<tag>`` (holding checkpoints-attempt-*). With ``--wait-final-h`` the read polls
until each run's final-step checkpoint exists (up to H hours) and otherwise reads the newest saved step.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time

import numpy as np

STARTED = time.time()
RATIO_ON_CAP = 0.999  # a slice "on the cap" (as law_ball.HiddenNormLog counts it)
INSIDE_TOL = 1e-4  # |W|/cap above 1 + this means the cap did not hold
BOUND_RTOL = 1e-5  # saved cap vs the closed form
KAPPA_STAR = {"d512": 1.6214265601799402, "d768": 1.263452925180407}  # r1621's config check


def log(msg: str) -> None:
    print(f"[lbe_caps {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def progress(fraction: float, **metrics) -> None:
    path = os.path.join(os.environ.get("LOOP_RUN_DIR", "."), "progress.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps({"fraction": round(min(max(fraction, 0.0), 1.0), 4), "metrics": metrics}) + "\n")


# ---------------------------------------------------------------- the run's Muon leaves and closed-form caps


def muon_leaves(rung: str, kappa_mult: float) -> tuple[dict, dict]:
    """{leaf name: (group, shape, cap)} for the Muon-labelled leaves, as the lbt arm's config builds them."""
    import equinox as eqx
    import jax
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.belay_loop import speedrun_arm as sa
    from experiments.grug.fast_track import belay_s7, law_ball
    from experiments.grug.fast_track.model import Transformer

    os.environ.setdefault("MARIN_PREFIX", sa.DATA_PREFIX)
    os.environ.setdefault("LOOP_GCS_DIR", "/tmp/lbe-store")
    steps = belay_s7.RUNGS[rung][1]
    _, extra = sa.ladder_label("lawball", 1.0, 0.1, 0.1, steps, 1.0, kappa_mult)
    config, _ = sa.build_config("lawball", 1, steps, f"lbe-{rung}-k{kappa_mult:g}", f"{sa.store()}/lbe/{rung}", rung, extra)
    opt = config.optimizer
    star = law_ball.law_kappa_star(float(opt.learning_rate) * float(opt.ball_lr_mult), 0.1)
    facts = {
        "steps": steps, "lr_max": float(opt.learning_rate), "ball_kappa_mult": opt.ball_kappa_mult,
        "law_ball_kappa": opt.law_ball_kappa, "law_ball_kappa_star": opt.law_ball_kappa_star, "kappa_star_recomputed": star,
    }  # fmt: skip
    # node lbx: d1024/d1280 have no earlier printed kappa*; there the config must equal the law recomputed here
    if (abs(opt.law_ball_kappa_star - KAPPA_STAR.get(rung, star)) > 1e-6 or abs(opt.law_ball_kappa_star - star) > 1e-9
            or abs(opt.law_ball_kappa - kappa_mult * star) > 1e-9):  # fmt: skip
        raise RuntimeError(f"{rung} k{kappa_mult}: config cap law differs from the expected one: {facts}")
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(config.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    labels = jax.tree.leaves(opt.create_mask(params))
    names = jax.tree.leaves(leaf_key_paths(params))
    leaves = jax.tree.leaves(params)
    out, all_labels = {}, {}
    for name, lab, leaf in zip(names, labels, leaves, strict=True):
        all_labels[str(name)] = str(lab)
        if lab in ("muonh", "kda_beta"):
            out[str(name)] = {"group": lab, "shape": list(leaf.shape),
                              "cap": float(opt.law_ball_kappa * law_ball.muon_update_norm(leaf.shape))}  # fmt: skip
    if not out:
        raise RuntimeError(f"{rung}: no Muon-matrix leaves in the config")
    facts["label_counts"] = {lab: sum(1 for v in all_labels.values() if v == lab) for lab in sorted(set(all_labels.values()))}
    return out, facts


# ---------------------------------------------------------------- checkpoint access (as ckpt_norms.py)


def list_steps(subdir: str) -> list[tuple[int, bool, str]]:
    """(step, permanent, url) of every complete checkpoint under the arm's tag dir, newest last."""
    import fsspec

    fs, path = fsspec.core.url_to_fs(subdir)
    proto = subdir.split("://", 1)[0] + "://" if "://" in subdir else ""
    found = []
    for d in fs.ls(path, detail=False):
        base = d.rstrip("/").rsplit("/", 1)[-1]
        if not base.startswith("checkpoints"):
            continue
        for s in fs.ls(d, detail=False):
            m = re.search(r"step-(\d+)$", s.rstrip("/"))
            if m and fs.exists(s.rstrip("/") + "/metadata.json"):
                found.append((int(m.group(1)), not base.endswith("-tmp"), proto + s.rstrip("/").removeprefix(proto)))
    return sorted(found)


async def array_paths(step_dir: str) -> list[str]:
    from levanter.checkpoint_manifest import read_manifest
    from levanter.tensorstore_serialization import _list_ocdbt_keys

    manifest = read_manifest(step_dir)
    if manifest is not None:
        return sorted(manifest.array_paths)
    keys = await _list_ocdbt_keys(step_dir)
    return sorted(k[: -len("/zarr.json")] for k in keys if k.endswith("/zarr.json"))


async def open_array(step_dir: str, path: str):
    import tensorstore as ts
    from levanter.tensorstore_serialization import _create_ocdbt_spec

    return await ts.open(_create_ocdbt_spec(step_dir, path), read=True)


async def slice_norms(store) -> np.ndarray:
    """Per-slice Frobenius norm with law_ball.slice_axes: 2-D one slice; >=3-D one slice per leading index."""
    shape = tuple(store.shape)
    if len(shape) == 2:
        x = np.asarray(await store.read(), dtype=np.float64)
        return np.asarray([math.sqrt(float((x**2).sum()))])
    out = []
    for i in range(shape[0]):
        x = np.asarray(await store[i].read(), dtype=np.float32)
        out.append(math.sqrt(float(np.sum(np.square(x, dtype=np.float64)))))
    return np.asarray(out)


def match(path: str, names: list[str], after: str | None = None) -> str | None:
    """The config leaf name a checkpoint array path belongs to (longest dotted-suffix match)."""
    canon = path.replace("/", ".")
    if after is not None:
        token = f".{after}."
        if token not in "." + canon:
            return None
        canon = ("." + canon).rsplit(token, 1)[1]
    best = None
    for n in names:
        if canon == n or canon.endswith("." + n):
            if best is None or len(n) > len(best):
                best = n
    return best


# ---------------------------------------------------------------- one run


async def read_run(run_id: str, rung: str, kappa_mult: float, step_dir: str, step: int, leaves: dict, control: bool):
    names = sorted(leaves)
    paths = await array_paths(step_dir)
    opt_paths = [p for p in paths if "opt_state" in p]
    model_paths = [p for p in paths if "opt_state" not in p]
    log(f"{run_id}: {len(paths)} arrays ({len(opt_paths)} optimizer); sample {paths[:4]}")
    param_of, bound_of, proj_of = {}, {}, {}
    for p in model_paths:
        n = match(p, names)
        if n is not None and (n not in param_of or len(p) < len(param_of[n])):
            param_of[n] = p
    for p in opt_paths:
        for key, table in (("bound", bound_of), ("projected", proj_of)):
            n = match(p, names, after=key)
            if n is not None:
                table.setdefault(n, []).append(p)
    if not param_of:
        raise RuntimeError(f"{run_id}: no Muon-leaf parameter arrays matched in {step_dir}; sample paths {paths[:20]}")
    from experiments.grug.fast_track.law_ball import family

    fam: dict[str, dict] = {}
    rows = []
    for n in names:
        f = family(n)
        entry = fam.setdefault(f, {"muon_leaves": 0, "capped_leaves": 0, "bound_found": 0, "ratios": [], "projected": [],
                                   "bound_rel_err_max": 0.0, "slices": 0})  # fmt: skip
        entry["muon_leaves"] += 1
        if n not in param_of:
            rows.append({"leaf": n, "missing_param": True})
            continue
        w = await slice_norms(await open_array(step_dir, param_of[n]))
        cap_formula = leaves[n]["cap"]
        row = {"leaf": n, "family": f, "shape": leaves[n]["shape"], "slices": int(w.size), "cap_formula": cap_formula,
               "w_min": float(w.min()), "w_max": float(w.max())}  # fmt: skip
        bounds = bound_of.get(n, [])
        if len(bounds) == 1:
            b = np.asarray(await (await open_array(step_dir, bounds[0])).read(), dtype=np.float64).reshape(-1)
            entry["bound_found"] += 1
            rel = float(np.max(np.abs(b / cap_formula - 1.0)))
            ratio = w / b if b.size == w.size else w / cap_formula
            inside = bool(np.all(ratio <= 1.0 + INSIDE_TOL))
            capped = rel < BOUND_RTOL and b.size == w.size and inside
            entry["bound_rel_err_max"] = max(entry["bound_rel_err_max"], rel)
            row.update({"bound_path": bounds[0], "bound_rel_err": rel, "bound_slices": int(b.size), "inside": inside})
        else:
            if bounds:
                row["bound_paths_ambiguous"] = bounds
            ratio, capped = w / cap_formula, False
        proj = proj_of.get(n, [])
        if len(proj) == 1:
            c = np.asarray(await (await open_array(step_dir, proj[0])).read(), dtype=np.float64).reshape(-1)
            entry["projected"].extend(c.tolist())
            row.update({"projected_min": float(c.min()), "projected_max": float(c.max())})
        entry["capped_leaves"] += int(capped)
        entry["ratios"].extend(ratio.tolist())
        entry["slices"] += int(w.size)
        row.update({"capped": capped, "ratio_min": float(ratio.min()), "ratio_median": float(np.median(ratio)),
                    "ratio_max": float(ratio.max())})  # fmt: skip
        rows.append(row)
        log(f"{run_id} {n}: slices {w.size} |W|/cap min {ratio.min():.5f} max {ratio.max():.5f} capped {capped}"
            + (f" projected {row['projected_min']:.0f}-{row['projected_max']:.0f}" if "projected_min" in row else ""))
    summary = {}
    for f, e in sorted(fam.items()):
        r = np.asarray(e["ratios"]) if e["ratios"] else np.asarray([np.nan])
        p = np.asarray(e["projected"]) if e["projected"] else None
        summary[f] = {
            "muon_leaves": e["muon_leaves"], "capped_leaves": e["capped_leaves"], "bound_found": e["bound_found"],
            "slices": e["slices"], "ratio_min": float(np.min(r)), "ratio_median": float(np.median(r)),
            "ratio_max": float(np.max(r)), "frac_slices_on_cap": float(np.mean(r > RATIO_ON_CAP)),
            "bound_rel_err_max": e["bound_rel_err_max"],
            "projected_steps_min": None if p is None else float(p.min()),
            "projected_frac_median": None if p is None else float(np.median(p) / max(step, 1)),
        }  # fmt: skip
    n_muon = sum(s["muon_leaves"] for s in summary.values())
    n_capped = sum(s["capped_leaves"] for s in summary.values())
    all_equal = all(s["muon_leaves"] == s["capped_leaves"] for s in summary.values())
    max_ratios = [s["ratio_max"] for s in summary.values()]
    fam_max_within_1pct = all(abs(m - 1.0) <= 0.01 for m in max_ratios)
    worst = min(summary.items(), key=lambda kv: kv[1]["ratio_max"])
    return {
        "run": run_id, "rung": rung, "kappa_mult": kappa_mult, "control": control, "step_dir": step_dir, "step": step,
        "muon_leaves": n_muon, "capped_leaves": n_capped, "families": len(summary),
        "families_all_capped": all_equal, "family_max_ratio_within_1pct": fam_max_within_1pct,
        "lowest_family_max_ratio": {"family": worst[0], "ratio_max": worst[1]["ratio_max"]},
        "bound_arrays_found": sum(s["bound_found"] for s in summary.values()),
        "unmatched_optimizer_bound_paths": [p for p in opt_paths if "/bound/" in p and match(p, names, "bound") is None][:20],
        "per_family": summary, "leaves": rows,
    }  # fmt: skip


def choose_step(subdir: str, final: int, wait_h: float, run_id: str) -> tuple[int, str]:
    deadline = time.time() + wait_h * 3600
    while True:
        steps = list_steps(subdir)
        perm_final = [s for s in steps if s[0] >= final and s[1]]
        if perm_final:
            return perm_final[-1][0], perm_final[-1][2]
        if time.time() >= deadline:
            if not steps:
                raise RuntimeError(f"{run_id}: no complete checkpoint under {subdir}")
            log(f"{run_id}: final step {final} not saved; reading newest saved step {steps[-1][0]}")
            return steps[-1][0], steps[-1][2]
        newest = steps[-1][0] if steps else 0
        log(f"{run_id}: waiting for step {final} (newest saved {newest})")
        progress(0.05 * newest / final, waiting_for=run_id, newest_step=newest)
        time.sleep(300)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="RUN_ID:RUNG:KAPPA_MULT:SUBDIR[:control]")
    ap.add_argument("--wait-final-h", type=float, default=0.0)
    args = ap.parse_args(argv)
    from rigging.filesystem.s3_compat import configure_coreweave_s3

    from experiments.grug.muon_mup_tpu.ckpt_norms import export_botocore_credentials

    configure_coreweave_s3()
    export_botocore_credentials()
    specs = []
    for spec in args.runs:
        parts = spec.split(":", 3)
        run_id, rung, kmult, rest = parts
        control = rest.endswith(":control")
        subdir = rest[: -len(":control")] if control else rest
        specs.append((run_id, rung, float(kmult), subdir, control))
    from experiments.grug.fast_track import belay_s7

    leaf_cache, results, facts = {}, [], {}
    for i, (run_id, rung, kmult, subdir, control) in enumerate(specs):
        key = (rung, kmult)
        if key not in leaf_cache:
            leaf_cache[key] = muon_leaves(rung, kmult)
            facts[f"{rung}-k{kmult:g}"] = leaf_cache[key][1]
            log(f"{rung} k{kmult:g}: {len(leaf_cache[key][0])} Muon leaves; {leaf_cache[key][1]}")
        leaves = leaf_cache[key][0]
        final = belay_s7.RUNGS[rung][1]
        for attempt in range(4):  # a temporary checkpoint can be rotated away mid-read; take the newest again
            step, step_dir = choose_step(subdir, final, args.wait_final_h if attempt == 0 else 0.0, run_id)
            log(f"{run_id}: reading {step_dir} (step {step} of {final})")
            try:
                res = asyncio.run(read_run(run_id, rung, kmult, step_dir, step, leaves, control))
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 3 or "-tmp/" not in step_dir:
                    raise
                log(f"{run_id}: read of temporary {step_dir} failed ({exc!r}); retrying on the newest step")
        res["final_step"] = final
        res["is_final"] = step >= final
        results.append(res)
        progress((i + 1) / len(specs), run=run_id, capped=res["capped_leaves"], muon=res["muon_leaves"])
    out_dir = os.environ.get("LOOP_RUN_DIR", ".")
    json.dump({"facts": facts, "runs": results}, open(os.path.join(out_dir, "lbe_caps.json"), "w"), indent=1)
    balls = [r for r in results if not r["control"]]
    controls = [r for r in results if r["control"]]
    metrics, state = {}, {}
    for r in results:
        tag = f"{r['run']}"
        metrics[f"{tag}_muon_leaves"] = r["muon_leaves"]
        metrics[f"{tag}_capped_leaves"] = r["capped_leaves"]
        metrics[f"{tag}_families"] = r["families"]
        metrics[f"{tag}_step"] = r["step"]
        metrics[f"{tag}_is_final"] = float(r["is_final"])
        metrics[f"{tag}_lowest_family_max_ratio"] = r["lowest_family_max_ratio"]["ratio_max"]
        for f, s in r["per_family"].items():
            state[f"{tag}/weight_matrix_norm_over_cap_max/{f}"] = s["ratio_max"]
            state[f"{tag}/weight_matrix_norm_over_cap_min/{f}"] = s["ratio_min"]
            state[f"{tag}/weight_matrix_norm_over_cap_median/{f}"] = s["ratio_median"]
            if s["projected_frac_median"] is not None:
                state[f"{tag}/projected_frac_median/{f}"] = s["projected_frac_median"]
        print(f"=== {tag} ({r['rung']} k{r['kappa_mult']:g}{' CONTROL' if r['control'] else ''}, step {r['step']}): "
              f"capped {r['capped_leaves']} / Muon {r['muon_leaves']} over {r['families']} families; "
              f"lowest family max |W|/cap {r['lowest_family_max_ratio']}", flush=True)  # fmt: skip
        for f, s in r["per_family"].items():
            print(f"    {f}: muon {s['muon_leaves']} capped {s['capped_leaves']} slices {s['slices']} |W|/cap "
                  f"min {s['ratio_min']:.5f} med {s['ratio_median']:.5f} max {s['ratio_max']:.5f} "
                  f"on-cap {s['frac_slices_on_cap']:.3f} projected-frac {s['projected_frac_median']}", flush=True)  # fmt: skip
    if balls:
        metrics["capped_equals_muon_leaves"] = float(all(r["families_all_capped"] for r in balls))
        metrics["family_max_ratio_within_1pct"] = float(all(r["family_max_ratio_within_1pct"] for r in balls))
        metrics["all_final"] = float(all(r["is_final"] for r in balls))
        metrics["min_family_max_ratio"] = min(r["lowest_family_max_ratio"]["ratio_max"] for r in balls)
        # the cap acted: every family's slices were projected back on some steps (lifetime count, not just the end)
        fracs = [s["projected_frac_median"] for r in balls for s in r["per_family"].values()]
        metrics["min_family_projected_frac"] = min((f for f in fracs if f is not None), default=0.0)
        metrics["families_never_projected"] = sum(1 for f in fracs if not f)
    if controls:  # the reader must find no ball on a no-ball run
        metrics["control_capped_leaves"] = sum(r["capped_leaves"] for r in controls)
        metrics["control_bound_arrays"] = sum(r["bound_arrays_found"] for r in controls)
    hours = (time.time() - STARTED) / 3600
    result = {"metrics": metrics, "state": state, "cost": 0.0, "cpu_hours": hours * 8,
              "kind": "read-only checkpoint analysis (no training, so no W&B run)", "tracking_url": None,
              "facts": facts}  # fmt: skip
    json.dump(result, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print(json.dumps(metrics, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
