"""W&B reader for the better-optimizer report, on top of ../wbread.py (stitched histories of resumed arms).

run(rid) returns {rid, project, name, display, state, summary, train: [(step, wall_s, loss)], paloma: [(step, loss)],
steps, step_time_s}, cached on disk under OPT_REPORT_CACHE (default $OPT/tools/cache); finished runs are never
refetched, others at most every 4 minutes. A resumed arm's W&B runs (and its checkpoint predecessors) are stitched by
step; wall-clock continues across a resume (each run's _runtime is offset to the previous run's at the resume step).
state is "finished" only when the ledger says the arm is done (W&B "finished" is also set by a paused attempt).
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


def _stitched_train(runs):
    """[(step, wall_s, loss)] over runs (oldest first); a later run replaces every earlier step at or after its first
    step (calc.stitch rule: a restart from scratch drops the abandoned attempt's later steps)."""
    merged = {}
    for r in runs:
        rows = [(int(x["_step"]), x.get("_runtime"), x["train/loss"])
                for x in r.scan_history(keys=["_step", "train/loss", "_runtime"], page_size=10000)
                if isinstance(x.get("train/loss"), (int, float))]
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


def run(rid, wandb_id=None):
    path = CACHE / f"{rid.replace('/', '__')}.json"
    if path.exists():
        c = json.loads(path.read_text())
        if c.get("state") == "finished" or time.time() - c.get("fetched", 0) < 240:
            return c
    runs = wbread.wandb_runs(wandb_id or rid)
    if not runs:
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
    pal_s, pal_v = wbread.series(rid if "/" not in rid else wandb_id or rid, "eval/paloma/macro_loss", runs)
    fp = wbread.final_paloma(rid, runs) if "/" not in rid else (pal_v[-1] if pal_v and state == "finished" else None)
    if fp is not None:
        summ["eval/paloma/macro_loss"] = fp
    else:
        summ.pop("eval/paloma/macro_loss", None)
    summ["steps"] = m["steps"]
    c = dict(rid=rid, project="/".join(last.path[:2]), name=last.id, display=last.display_name, state=state,
             summary=summ, train=_stitched_train(runs), paloma=list(zip(pal_s, pal_v)), steps=m["steps"],
             step_time_s=m["step_time_s"], anneal_start=m["anneal_start"], fetched=time.time())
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
