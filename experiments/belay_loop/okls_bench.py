# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls stage-1 step 1 (kernel first): time the optimizer update alone, OKLS against the default Muon direction, on
the real Belay param tree at one rung (8xH100 or a 4xGB200 tray), and profile where OKLS's time goes.

    ARM_MODULE=experiments.belay_loop.okls_bench bash experiments/belay_loop/arm.sh gpu --rung d512 \
        --cells muon+okls+okls:okls_impl=kernel,okls_mm=bf16x3 --iters 20 --profile okls+okls:okls_impl=kernel

Per cell: build the speedrun recipe's optimizer (default v1: family pin rho 1.25, X0281's Adam side; ``okls`` adds
``matrix_direction=okls``; ``cell:k=v,k=v`` adds opt-sets; cells are separated by ``+``, which no shell treats
specially: r14010's ``;`` ended the arm's shell command after the first cell), init the train state on the recipe's mesh, then jit
``optimizer.update`` on fixed random gradients and time ``--iters`` calls after 3 warm-up calls (the warm start and
compile). ``--profile`` cells also run 5 calls under ``jax.profiler`` and report device time by op and by named scope
(``okls_warm/ema/root/dir``), plus device busy time vs wall time (host/sync gaps). No training and no data: the
gradient is random, which is all the update's cost depends on. Everything lands in result.json (an arm returns only
result.json and stdout)."""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import glob
import json
import os
import re
import time
from pathlib import Path

DEFAULT_V1 = {"RADIAL_PIN": "family", "RADIAL_PIN_RHO": "1.25", "ADAM_ALIGN": "muonc"}
RUNG_VARIANT = {"d512": "softcap-tld-hlw-speedrun", "d768": "softcap-tld-hlw-d768"}


def split_cells(arg: str) -> list[str]:
    """``muon+okls:okls_impl=kernel,okls_mm=bf16x3`` -> cells. ``;`` is refused: in an arm command it ends the shell
    command (r14010 benchmarked only its first cell)."""
    if ";" in arg:
        raise ValueError(f"separate cells with '+', not ';': {arg!r}")
    return [c for c in arg.split("+") if c]


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/okls-bench"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cell_extras(cell: str) -> tuple[str, tuple[str, ...]]:
    """``muon`` | ``okls`` | ``<base>:k=v,k=v`` -> (name, opt-sets on top of default v1)."""
    from experiments.belay_loop.speedrun_arm import adam_align_extras, okls_extras, radial_pin_extras

    base, _, sets = cell.partition(":")
    extra, _ = radial_pin_extras((), DEFAULT_V1)
    extra, _ = adam_align_extras(extra, DEFAULT_V1)
    extra = (*extra, "radial_muonh_cap=2.0")
    if base == "okls":
        extra, _ = okls_extras(extra, {"OKLS": "1"})
    elif base != "muon":
        raise ValueError(f"cell base must be muon or okls, got {base!r}")
    return cell, (*extra, *(s for s in sets.split(",") if s))


@contextlib.contextmanager
def ablation_env(ablate: str):
    """OKLS_KERNEL_ABLATE for the whole cell: the sphere step (and so the kernel transform) is built lazily inside the
    schedule, at trace time, so setting it only around ``config.optimizer.build`` (r14083) left every ablated cell
    compiling the unablated program."""
    old = os.environ.get("OKLS_KERNEL_ABLATE")
    os.environ["OKLS_KERNEL_ABLATE"] = ablate
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("OKLS_KERNEL_ABLATE", None)
        else:
            os.environ["OKLS_KERNEL_ABLATE"] = old


def same_program_ablations(results: list[dict]) -> list[str]:
    """Ablated cells whose compiled update is the same program as their unablated base cell's (the ablation did not
    take effect)."""
    sha = {r["cell"]: r.get("hlo_sha") for r in results}
    bad = []
    for r in results:
        base, _, ablate = r["cell"].partition("!")
        if ablate and r.get("hlo_sha") and sha.get(base) == r["hlo_sha"]:
            bad.append(r["cell"])
    return bad


def build(cell: str, rung: str, steps: int):
    from experiments.belay_loop.speedrun_arm import build_config, detect_hardware, fit_hardware

    name, extra = cell_extras(cell.partition("!")[0])
    config, _ = build_config(RUNG_VARIANT[rung], 408, steps, f"oklsbench-{re.sub(r'[^a-z0-9]+', '-', name)}",
                             f"/tmp/okls-bench/{name}", rung, extra)
    kind, _ = detect_hardware()
    return fit_hardware(config, kind), kind


def cycle_median_ms(times: list[float], k: int) -> float:
    """The per-update cost, robust to stray slow calls: the median over every window of k consecutive calls of their
    mean (each window holds exactly one root refresh when roots are recomputed every k-th update), in ms."""
    k = max(1, int(k))
    if len(times) < k:
        raise ValueError(f"need at least {k} timed calls, got {len(times)}")
    windows = sorted(sum(times[i:i + k]) / k for i in range(len(times) - k + 1))
    return 1e3 * windows[len(windows) // 2]


def leaf_shapes(params) -> list[str]:
    import jax

    out = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
        if hasattr(leaf, "ndim") and leaf.ndim >= 2:
            out.append(f"{jax.tree_util.keystr(path)} {tuple(leaf.shape)} {leaf.dtype}")
    return out


def op_kind(name: str) -> str:
    """A kernel's name without XLA's numeric suffixes and template arguments: ``gemm_fusion_dot_general_3135`` ->
    ``gemm_fusion_dot_general``, ``ncclDevKernel_AllGather_RING(...)`` -> ``ncclDevKernel_AllGather_RING``."""
    return re.sub(r"(_\d+)+$", "", name.split("(")[0].split("<")[0])


def summarize_trace(trace_dir: str, calls: int) -> dict:
    """Device time on GPU 0 by op name and by named scope, and busy time, from the XPlane trace."""
    from jax.profiler import ProfileData

    files = sorted(glob.glob(f"{trace_dir}/**/*.xplane.pb", recursive=True))
    if not files:
        return {"error": f"no xplane.pb under {trace_dir}"}
    data = ProfileData.from_file(files[-1])
    planes = [p for p in data.planes if re.search(r"GPU:0$|/device:GPU:0\b", p.name)]
    if not planes:
        return {"error": "no GPU:0 plane", "planes": [p.name for p in data.planes]}
    lines = {}
    for line in planes[0].lines:
        by_op, by_scope, busy, n = collections.Counter(), collections.Counter(), 0, 0
        kind_n, kind_ns = collections.Counter(), collections.Counter()
        stat_names = set()
        for ev in line.events:
            dur = ev.duration_ns
            busy += dur
            n += 1
            by_op[ev.name] += dur
            kind = op_kind(ev.name)
            kind_n[kind] += 1
            kind_ns[kind] += dur
            stats = {}
            try:
                stats = {k: v for k, v in ev.stats}
            except Exception:  # noqa: BLE001
                pass
            stat_names.update(stats)
            src = " ".join(str(stats.get(k, "")) for k in ("tf_op", "long_name", "name", "hlo_op"))
            scope = next((s for s in ("okls_warm", "okls_ema", "okls_root", "okls_dir") if s in src), None)
            if scope is None:
                scope = "other_okls" if "okls" in src else ("muon_ns" if "newton" in src.lower() else "other")
            by_scope[scope] += dur
        lines[line.name] = {
            "events": n,
            "events_per_call": n / calls,
            "busy_ms_per_call": busy / 1e6 / calls,
            "by_scope_ms_per_call": {k: v / 1e6 / calls for k, v in by_scope.most_common()},
            "top_ops_ms_per_call": [(k, round(v / 1e6 / calls, 3)) for k, v in by_op.most_common(25)],
            # where the kernel count comes from: (kind, kernels per call, ms per call), most kernels first
            "kinds_per_call": [(k, round(c / calls, 1), round(kind_ns[k] / 1e6 / calls, 3))
                               for k, c in kind_n.most_common(30)],
            "stat_names": sorted(stat_names)[:30],
        }
    return {"plane": planes[0].name, "lines": lines}


def okls_stats_check(config, opt_state) -> dict:
    """The training hook's diagnostics (``okls_stats``) on this cell's state, on the real mesh: the hook failed on
    8 GPUs while its CPU tests passed (r14020, r14066), so the bench checks it on hardware in minutes."""
    from experiments.grug.fast_track.okls_stats import find_okls_factors, make_okls_stats, path_name, summarize

    import jax

    opt = config.optimizer
    found = find_okls_factors(opt_state)
    if not found:
        return {"stats_ok": False, "stats_error": "no OKLS state"}
    try:
        t0 = time.perf_counter()
        res = jax.device_get(make_okls_stats(float(opt.okls_eps), float(opt.okls_beta2))([f for _, f in found]))
        row = summarize([path_name(p) for p, _ in found], res)
        keep = {k: v for k, v in row.items() if "/fam/" not in k}
        return {"stats_ok": True, "stats_s": time.perf_counter() - t0, "stats": keep}
    except Exception as exc:  # noqa: BLE001
        return {"stats_ok": False, "stats_error": repr(exc)[:3000]}


def bench(cell: str, rung: str, steps: int, iters: int, profile: bool, stats: bool = False) -> dict:
    # ``cell!root,warm``: the kernel skips those parts (OKLS_KERNEL_ABLATE), to time each part by difference; such
    # cells give wrong directions.
    with ablation_env(cell.partition("!")[2]):
        return _bench(cell, rung, steps, iters, profile, stats)


def _bench(cell: str, rung: str, steps: int, iters: int, profile: bool, stats: bool) -> dict:
    import jax
    import jax.numpy as jnp
    from haliax.partitioning import set_mesh
    from levanter.grug.sharding import compact_grug_mesh

    from experiments.grug.fast_track.train import initial_state

    config, kind = build(cell, rung, steps)
    trainer = config.trainer.trainer
    ablate = cell.partition("!")[2]
    optimizer = config.optimizer.build(steps)
    mesh = compact_grug_mesh(expert_axis_size=config.trainer.expert_axis_size,
                             replica_axis_size=config.trainer.replica_axis_size)
    out = {"cell": cell, "hardware": kind, "mesh": {k: int(v) for k, v in mesh.shape.items()}}
    with set_mesh(mesh):
        state = jax.jit(lambda k: initial_state(config.model, optimizer=optimizer, mp=trainer.mp, key=k))(
            jax.random.PRNGKey(0))
        params, opt_state = state.params, state.opt_state

        def noise(i, p):
            if not jnp.issubdtype(p.dtype, jnp.floating):
                return p
            g = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(1), i), p.shape, jnp.float32)
            return jax.sharding.reshard((1e-3 * g).astype(p.dtype), jax.typeof(p).sharding.spec)

        leaves, treedef = jax.tree_util.tree_flatten(params)
        grads = jax.jit(lambda ps: treedef.unflatten([noise(i, p) for i, p in enumerate(ps)]))(leaves)
        update = jax.jit(lambda g, s, p: optimizer.update(g, s, p))
        out["hlo_sha"] = hashlib.sha1(update.lower(grads, opt_state, params).as_text().encode()).hexdigest()[:16]
        t0 = time.perf_counter()
        upd, opt_state = update(grads, opt_state, params)
        jax.block_until_ready((upd, opt_state))
        out["first_call_s"] = time.perf_counter() - t0
        for _ in range(2):
            upd, opt_state = update(grads, opt_state, params)
        jax.block_until_ready((upd, opt_state))
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            upd, opt_state = update(grads, opt_state, params)
            jax.block_until_ready((upd, opt_state))
            times.append(time.perf_counter() - t0)
        # the mean over whole refresh cycles: with roots every k-th update the times alternate (k = 2: refresh and
        # kept), so the median is one of the two and only the mean is the per-update cost
        out["update_ms_mean"] = 1e3 * sum(times) / len(times)
        # r14374: a few slow calls on a GB200 host put Muon's mean at 44.5 ms against a 31.3 ms median
        out["update_ms_cycle_median"] = cycle_median_ms(times, getattr(config.optimizer, "okls_refresh_every", 1))
        out["update_ms_times"] = [round(1e3 * t, 3) for t in times]
        times = sorted(times)
        out["update_ms_median"] = 1e3 * times[len(times) // 2]
        out["update_ms_min"] = 1e3 * times[0]
        t0 = time.perf_counter()
        for _ in range(iters):
            upd, opt_state = update(grads, opt_state, params)
        jax.block_until_ready((upd, opt_state))
        out["update_ms_pipelined"] = 1e3 * (time.perf_counter() - t0) / iters
        finite = jax.tree.map(lambda u: jnp.all(jnp.isfinite(u)) if jnp.issubdtype(u.dtype, jnp.floating) else True,
                              upd)
        out["update_finite"] = bool(all(bool(x) for x in jax.tree.leaves(finite)))
        out["ablate"] = ablate
        if profile:
            trace_dir = str(run_dir() / f"trace-{re.sub(r'[^a-z0-9]+', '-', cell)}")
            jax.profiler.start_trace(trace_dir)
            for _ in range(5):
                upd, opt_state = update(grads, opt_state, params)
            jax.block_until_ready((upd, opt_state))
            jax.profiler.stop_trace()
            try:
                out["profile"] = summarize_trace(trace_dir, 5)
            except Exception as exc:  # noqa: BLE001
                out["profile"] = {"error": repr(exc)}
        if stats:
            out.update(okls_stats_check(config, opt_state))
        out["leaves"] = leaf_shapes(params)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rung", default="d512", choices=sorted(RUNG_VARIANT))
    parser.add_argument("--steps", type=int, default=3030)
    parser.add_argument("--cells", default="muon+okls", help="'+'-separated cells")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--profile", default="okls", help="'+'-separated cells to profile")
    parser.add_argument("--stats", default="", help="'+'-separated cells to run the okls_stats hook's stats on")
    args = parser.parse_args(argv)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax-compilation-cache")
    results, metrics, ok = [], {}, True
    for cell in split_cells(args.cells):
        try:
            res = bench(cell, args.rung, args.steps, args.iters, cell in split_cells(args.profile),
                        cell in split_cells(args.stats))
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            res, ok = {"cell": cell, "error": repr(exc)[:2000]}, False
        print(json.dumps({k: v for k, v in res.items() if k != "leaves"}, indent=1, default=str)[:20000], flush=True)
        results.append(res)
        key = re.sub(r"[^a-z0-9]+", "_", cell.lower()).strip("_")
        for m in ("update_ms_mean", "update_ms_cycle_median", "update_ms_median", "update_ms_min", "update_ms_pipelined", "first_call_s"):
            if m in res:
                metrics[f"{key}_{m}"] = res[m]
        if "stats_ok" in res:
            metrics[f"{key}_stats_ok"] = float(res["stats_ok"])
            ok = ok and res["stats_ok"]
    bad = same_program_ablations(results)
    if bad:
        print(f"ablation had no effect (same program as the base cell): {bad}", flush=True)
        ok = False
    metrics["bench_ok"] = float(ok)
    out = {"metrics": metrics, "state": {}, "tracking_url": "", "results": results}
    (run_dir() / "result.json").write_text(json.dumps(out, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
