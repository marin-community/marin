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


def source_filter(rid: str) -> dict:
    """W&B filter for every source run of arm `rid`: loop runs are named "...-<rid>-..." and the d1536 harness's
    "<rid>-d1536-..." (no leading dash), so the id may start the name."""
    return {"display_name": {"$regex": f"(^|-){rid}-"}}


def source_paths(rid: str) -> list[str]:
    import wandb

    api = wandb.Api(timeout=120)
    runs = api.runs(SRC, filters=source_filter(rid))
    return [f"{SRC}/{r.id}" for r in runs]


def copy_one(path: str) -> str:
    import wandb

    api = wandb.Api(timeout=120)
    src = api.run(path)
    for cand in (src.id, f"{src.id}-copy"):
        try:
            done = api.run(f"{DST_ENTITY}/{DST_PROJECT}/{cand}")
            if done.state == "finished":
                return f"skip {cand} (already copied)"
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
    kwargs = dict(entity=DST_ENTITY, project=DST_PROJECT, name=src.name, config=config,
                  tags=list(src.tags or []) + ["copied-from-understanding-sam"], group=src.group,
                  notes=f"Copied from {src.url}", resume="allow", settings=settings)
    # A half-written copy that was deleted leaves its id unusable (W&B 410 "previously created and deleted"), and a
    # second wandb.init in the same process after that error runs offline and uploads nothing. So the id is chosen
    # before init: ``--new-id`` (COPY_ID_SUFFIX) gives every run of this pass the id <id>-copy, and mode is online so
    # a failure raises instead of logging offline.
    run = wandb.init(id=src.id + os.environ.get("COPY_ID_SUFFIX", ""), mode="online", **kwargs)
    rows = 0
    for step, data in ordered_rows(src.scan_history(page_size=500)):
        run.log(data, step=step)
        rows += 1
    for k, v in json.loads(json.dumps(dict(src.summary), default=str)).items():
        if not k.startswith("_"):
            c = conv(v)
            if c is not None:
                run.summary[k] = c
    url = run.url
    dst_path = "/".join(run.path) if hasattr(run, "path") else f"{DST_ENTITY}/{DST_PROJECT}/{run.id}"
    run.finish()
    have = wait_for_rows(api, dst_path, rows)
    if have < rows:
        raise RuntimeError(f"copy of {src.id} holds {have} history rows of {rows} logged ({url})")
    return f"copied {src.id} rows={rows} -> {url}"


def ordered_rows(rows) -> list:
    """[(step, data)] in increasing step order, one entry per step (rows at the same step merged), keys starting with
    "_" dropped and values converted by conv. W&B's scan_history of a resumed source run can return a later
    resume's segment before the earlier steps (r13959: 18014.. first), and the target drops every step logged below
    its current step, so the copy must log in step order (r14254 kept only 12375 of 30389 rows)."""
    by_step: dict = {}
    for row in rows:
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
            by_step.setdefault(int(step), {}).update(data)
    return sorted(by_step.items())


def wait_for_rows(api, path: str, want: int, timeout_s: float = 600, every_s: float = 20) -> int:
    """History line count of the target run once it reaches `want` (W&B indexes a finished run's history with some
    lag), or the last count seen after `timeout_s`."""
    import time

    have, t0 = 0, time.time()
    while True:
        try:
            have = int(getattr(api.run(path), "historyLineCount", 0) or 0)
        except Exception:
            pass
        if have >= want or time.time() - t0 > timeout_s:
            return have
        time.sleep(every_s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--new-id", action="store_true", help="copy under the id <id>-copy (ids of deleted copies)")
    p.add_argument("rids", nargs="+")
    a = p.parse_args()
    if a.new_id:
        os.environ["COPY_ID_SUFFIX"] = "-copy"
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
