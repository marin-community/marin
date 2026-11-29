# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator (2026-11-28, the person): copy the belay-wn runs cited in marin-community/marin#11785 from W&B
``understanding-sam/research-loop-belay-wn`` to ``marin-community/belay-wn``. Each source run becomes a new run with
the same id, name, config (plus ``copied_from``), tags, group, every logged history row at its own step and the
summary. Histograms are rebuilt; other media are skipped. A run that already exists finished in the target is left
alone, so the copy can be rerun. Usage: python -m experiments.belay_loop.wandb_copy [--workers N] rID [rID ...]"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

SRC = "understanding-sam/research-loop-belay-wn"
DST_ENTITY, DST_PROJECT = "marin-community", "belay-wn"


def conv(v):
    import wandb

    if isinstance(v, bool) or isinstance(v, (int, float, str)):
        return v
    if isinstance(v, dict) and v.get("_type") == "histogram":
        try:
            return wandb.Histogram(np_histogram=(v["values"], v["bins"]))
        except Exception:
            return None
    return None


def source_paths(rid: str) -> list[str]:
    import wandb

    api = wandb.Api(timeout=120)
    runs = api.runs(SRC, filters={"display_name": {"$regex": f"-{rid}-"}})
    return [f"{SRC}/{r.id}" for r in runs]


def copy_one(path: str) -> str:
    import wandb

    api = wandb.Api(timeout=120)
    src = api.run(path)
    try:
        done = api.run(f"{DST_ENTITY}/{DST_PROJECT}/{src.id}")
        if done.state == "finished":
            return f"skip {src.id} (already copied)"
    except Exception:
        pass
    settings = wandb.Settings(silent=True)
    for name in ("x_disable_stats", "_disable_stats"):
        try:
            setattr(settings, name, True)
            break
        except Exception:
            continue
    config = dict(src.config)
    config["copied_from"] = src.url
    run = wandb.init(entity=DST_ENTITY, project=DST_PROJECT, id=src.id, name=src.name, config=config,
                     tags=list(src.tags or []) + ["copied-from-understanding-sam"], group=src.group,
                     notes=f"Copied from {src.url}", resume="allow", settings=settings)
    rows = 0
    for row in src.scan_history(page_size=500):
        step = row.get("_step")
        if step is None:
            continue
        data = {}
        for k, v in row.items():
            if k.startswith("_"):
                continue
            c = conv(v)
            if c is not None:
                data[k] = c
        if data:
            run.log(data, step=int(step))
            rows += 1
    for k, v in json.loads(json.dumps(dict(src.summary), default=str)).items():
        if not k.startswith("_"):
            c = conv(v)
            if c is not None:
                run.summary[k] = c
    url = run.url
    run.finish()
    return f"copied {src.id} rows={rows} -> {url}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("rids", nargs="+")
    a = p.parse_args()
    paths = []
    for rid in a.rids:
        found = source_paths(rid)
        print(f"{rid}: {len(found)} source run(s)", flush=True)
        paths += found
    ok = fail = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(copy_one, p): p for p in paths}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
                ok += 1
            except Exception as e:
                print(f"FAILED {futs[f]}: {type(e).__name__}: {e}", flush=True)
                fail += 1
    print(f"done: {ok} ok, {fail} failed, {len(paths)} source runs", flush=True)
    out = os.path.join(os.environ.get("LOOP_RUN_DIR", "."), "result.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"metrics": {"copied": ok, "failed": fail, "sources": len(paths)}}, open(out, "w"))
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
