"""W&B reader for the better-optimizer report, on top of ../wbread.py (stitched histories of resumed arms).

run(rid) returns {rid, project, name, display, state, summary, train: [(step, wall_s, loss)], paloma: [(step, loss)],
steps, step_time_s}, cached on disk under OPT_REPORT_CACHE (default $OPT/tools/cache); finished runs are never
refetched, others at most every 4 minutes. A resumed arm's W&B runs (and its checkpoint predecessors) are stitched by
step; wall-clock continues across a resume (each run's _runtime is offset to the previous run's at the resume step).
state is "finished" only when the ledger says the arm is done (W&B "finished" is also set by a paused attempt).
Within one process each run is fetched at most once; an arm the ledger lists as queued with no progress is not looked up, and one it
lists as failed or cancelled is final like a finished one. prefetch(rids) fetches many runs in parallel.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import wbread  # noqa: E402

OPT = Path(os.environ.get("OPT", "/scr/kaiyue/research-loop-test/rc-probe/settings-runs/belay-wn/sessions/operator-optimizer"))
CACHE = Path(os.environ.get("OPT_REPORT_CACHE", OPT / "tools" / "cache"))
CACHE.mkdir(parents=True, exist_ok=True)


PAL = "eval/paloma/macro_loss"


def _per_run(runs, old):
    """{W&B path: {state, train: [[step, runtime, loss]], pal: [[step, paloma]]}} for each W&B run of an arm. A run
    already cached and no longer running is reused as is; a running one is extended from its last cached step
    (scan_history min_step), so a long resumed arm costs only its new steps per rebuild, not its whole history."""
    out = {}
    for r in runs:
        p = "/".join(r.path)
        o = old.get(p)
        if o and o["state"] != "running" and r.state != "running":
            out[p] = o
            continue
        tr, pa = (o["train"], o["pal"]) if o else ([], [])
        rows = r.scan_history(keys=["_step", "train/loss", "_runtime"], page_size=10000,
                              min_step=tr[-1][0] + 1 if tr else 0)
        tr = tr + [[int(x["_step"]), x.get("_runtime"), x["train/loss"]] for x in rows
                   if isinstance(x.get("train/loss"), (int, float))]
        rows = r.scan_history(keys=["_step", PAL], page_size=10000, min_step=pa[-1][0] + 1 if pa else 0)
        pa = pa + [[int(x["_step"]), float(x[PAL])] for x in rows if isinstance(x.get(PAL), (int, float))]
        out[p] = dict(state=r.state, train=tr, pal=pa)
    return out


def _stitched_train(per_run):
    """[(step, wall_s, loss)] over runs (oldest first); a later run replaces every earlier step at or after its first
    step (calc.stitch rule: a restart from scratch drops the abandoned attempt's later steps)."""
    merged = {}
    for rows in per_run:
        if not rows:
            continue
        first = rows[0][0]
        for s in [s for s in merged if s >= first]:
            del merged[s]
        prev = [merged[s][0] for s in merged if s < first and merged[s][0] is not None]
        off = max(prev) if prev else 0.0
        r0 = rows[0][1] or 0.0
        for s, t, l in rows:
            merged[s] = ((off + (t - r0)) if (t is not None and prev) else t, l)
    return [(s, merged[s][0], merged[s][1]) for s in sorted(merged)]


CACHE_VERSION = 3  # 2: spliced arms read from their finishing attempt (a cache written before that is refetched)


def finishing_every10(rid):
    """{step k: mean train loss of steps k..k+9} of a finished arm's finishing attempt, from runs/<rid>/result.json
    (train_loss_every10). A from-scratch restart rewrites every step of the arm's step records, so for an arm whose W&B
    run was spliced (attempt 1's early steps + the rerun's later ones) this is the finishing attempt alone."""
    path = Path(wbread.CAMPAIGN) / "runs" / rid / "result.json"
    if "/" in rid or not path.exists() or wbread.ledger().get(rid, {}).get("status") != "done":
        return {}
    try:
        subs = (json.loads(path.read_text()).get("runs") or {}).values()
    except ValueError:
        return {}
    for sub in subs:
        e = sub.get("train_loss_every10") or {}
        if e:
            return {int(k): float(v) for k, v in e.items()}
    return {}


_MEMO = {}


def run(rid, wandb_id=None):
    if rid not in _MEMO:
        _MEMO[rid] = _run(rid, wandb_id)
    return _MEMO[rid]


def prefetch(rids, workers=8):
    """Fetch every run of `rids` once, in parallel (the report then reads them from memory)."""
    from concurrent.futures import ThreadPoolExecutor
    wbread.ledger()  # load once before the threads start
    todo = sorted({r for r in rids if r and r not in _MEMO})

    def one(rid):
        try:
            return rid, _run(rid)
        except Exception as e:  # noqa: BLE001  (one failed lookup must not stop the report)
            print("W&B lookup failed", rid, e)
            return rid, None
    with ThreadPoolExecutor(workers) as ex:
        for rid, c in ex.map(one, todo):
            _MEMO[rid] = c


def _finishing_train(rid, train, spliced):
    """The train curve without an abandoned attempt's W&B steps; when the arm has finished, those steps are filled from
    its finishing attempt's own 10-step means (each step k..k+9 gets the mean; wall time unknown), so a spliced control
    still spans the whole run."""
    if not spliced:
        return train
    e = finishing_every10(rid)
    # whole 10-step blocks: a block that straddles the restart point is taken from the record entirely, so every block
    # mean is exactly the finishing attempt's
    blocks = {k for k in e if any(lo < k + 10 and k < hi for lo, hi in spliced)}
    keep = [t for t in train if not any(lo <= t[0] < hi for lo, hi in spliced) and (t[0] // 10) * 10 not in blocks]
    fill = [(s, None, e[k]) for k in sorted(blocks) for s in range(k, k + 10)]
    return sorted(keep + fill)


def _run(rid, wandb_id=None):
    path = CACHE / f"{rid.replace('/', '__')}.json"
    status = wbread.ledger().get(rid, {}).get("status") if "/" not in rid else None
    if status == "queued" and not (wbread.ledger().get(rid, {}).get("progress") or 0):
        return None  # never started; a requeued arm (outage fence) keeps its history
    old = {}
    if path.exists():
        c = json.loads(path.read_text())
        if c.get("state") == "none" and status in ("done", "failed", "cancelled"):
            return None  # an arm that never logged to W&B (e.g. a benchmark)
        final = c.get("state") == "finished" or (c.get("state") == "crashed" and status in ("failed", "cancelled"))
        if c.get("v") == CACHE_VERSION and (final or time.time() - c.get("fetched", 0) < 240):
            return c
        old = c.get("per_run") or {}
    runs = wbread.wandb_runs(wandb_id or rid)
    if not runs:
        if status in ("done", "failed", "cancelled"):
            path.write_text(json.dumps(dict(rid=rid, state="none", fetched=time.time())))
        return None
    m = wbread.meta(rid, runs)
    last = runs[-1]
    status = m["status"]
    if "/" in rid:
        state = last.state
    elif status == "done":
        state = "finished"
    elif status in ("failed", "cancelled", "stopped"):
        state = "crashed"
    else:
        state = "running" if last.state == "running" else (status or last.state)
    summ = {k: v for k, v in dict(last.summary).items() if isinstance(v, (int, float, str)) and not k.startswith("_wandb")}
    per = _per_run(runs, old)
    rows = [per["/".join(r.path)] for r in runs]
    pal = wbread.stitch([{s: {PAL: v} for s, v in x["pal"]} for x in rows], [x["train"][0][0] if x["train"] else None
                                                                             for x in rows])
    spliced = wbread.spliced_ranges(rid)  # a restart into the old W&B run: read the finishing attempt only
    pal = wbread.drop_ranges(pal, spliced)
    pal_s = sorted(s for s, v in pal.items() if PAL in v)
    pal_v = [float(pal[s][PAL]) for s in pal_s]
    if "/" in rid:
        fp = pal_v[-1] if pal_v and state == "finished" else None
    elif m["paloma"] is not None:
        fp = float(m["paloma"])
    else:  # wbread.final_paloma without a second history scan
        fp = pal_v[-1] if pal_s and m["steps"] and pal_s[-1] >= m["steps"] - 2 else None
    if fp is not None:
        summ[PAL] = fp
    else:
        summ.pop(PAL, None)
    summ["steps"] = m["steps"]
    c = dict(rid=rid, project="/".join(last.path[:2]), name=last.id, display=last.display_name, state=state,
             summary=summ, train=_finishing_train(rid, _stitched_train([x["train"] for x in rows]), spliced),
             paloma=list(zip(pal_s, pal_v)), steps=m["steps"], step_time_s=m["step_time_s"],
             anneal_start=m["anneal_start"], fetched=time.time(), per_run=per, v=CACHE_VERSION)
    c["filled"] = bool(spliced) and bool(finishing_every10(rid))
    path.write_text(json.dumps(c))
    return c


if __name__ == "__main__":
    for rid in sys.argv[1:]:
        c = run(rid)
        if c is None:
            print(rid, "not found")
            continue
        print(rid, c["project"], c["state"], c["name"][:60], "train pts", len(c["train"]),
              "last step", c["train"][-1][0] if c["train"] else None, "of", c["steps"],
              "paloma", c["summary"].get("eval/paloma/macro_loss"))
