"""Light W&B / ledger reads for the operator-optimizer instrument tools (tiger6-safe: no JAX, no training).

Run ids are rloop arm ids (r14007). A rid's W&B runs are found from, in order: the ledger row's tracking_url, the
tracking_url lines in runs/<rid>/progress.jsonl, and a search for W&B ids ``^bs-<rid>-`` / display names ``-<rid>-``
in both campaign projects. A resumed arm can span several W&B runs; histories are stitched by step, a later run replacing every
earlier step at or after its own first train step (calc.stitch: a restart from scratch must not leave the abandoned
attempt's later steps behind), and the ledger's ``checkpoints_of`` predecessor chain is followed so early steps are not
lost.
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from calc import drop_ranges, fill_blocks, refused_ranges, stitch  # noqa: E402

CAMPAIGN = os.environ.get("RLOOP_ROOT", "/scr/kaiyue/research-loop-test/rc-probe/settings-runs/belay-wn")
PROJECTS = ("marin-community/belay-wn", "understanding-sam/research-loop-belay-wn")
_LEDGER = None
_API = None
_START: dict = {}
_SPLICE: dict = {}


def api():
    global _API
    if _API is None:
        import wandb

        _API = wandb.Api(timeout=90)
    return _API


def ledger() -> dict:
    """Last ledger row per arm id."""
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = {}
        with open(os.path.join(CAMPAIGN, "ledger.jsonl")) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("id"):
                    _LEDGER[d["id"]] = d
    return _LEDGER


def progress_rows(rid: str) -> list[dict]:
    path = os.path.join(CAMPAIGN, "runs", rid, "progress.jsonl")
    out = []
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def _url_path(url: str) -> str | None:
    m = re.search(r"wandb\.ai/([^/]+)/([^/]+)/runs/([^/?#\s]+)", url or "")
    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else None


def predecessor(rid: str) -> str | None:
    """The arm whose checkpoint `rid` resumed from: ledger checkpoints_of, else BELAY_PAIR_PREDECESSOR=...-r<id>."""
    row = ledger().get(rid, {})
    if row.get("checkpoints_of"):
        return row["checkpoints_of"]
    m = re.search(r"BELAY_PAIR_PREDECESSOR=\S*?-(r\d+)\b", row.get("command") or "")
    return m.group(1) if m else None


def wandb_runs(rid: str, follow_predecessors: bool = True) -> list:
    """All W&B runs that hold steps of arm `rid` (and its checkpoints_of predecessors), oldest first.

    `rid` may also be a W&B run path (entity/project/id), e.g. a reference run outside the loop's ledger."""
    if "/" in rid:
        return [api().run(rid)]
    paths: list[str] = []
    row = ledger().get(rid, {})
    for url in [row.get("tracking_url")] + [(p.get("metrics") or {}).get("tracking_url") for p in progress_rows(rid)]:
        p = _url_path(url or "")
        if p and p not in paths:
            paths.append(p)
    runs = {}
    for p in paths:
        try:
            r = api().run(p)
            runs[r.path and "/".join(r.path)] = r
        except Exception:  # noqa: BLE001  (a stale URL is not fatal; the search below may still find it)
            pass
    for proj in PROJECTS:
        try:
            found = api().runs(proj, filters={"$or": [{"name": {"$regex": f"^bs-{rid}-"}},
                                                      {"display_name": {"$regex": f"(^|-){rid}-"}}]}, per_page=50)
            for r in found:
                runs["/".join(r.path)] = r
        except Exception:  # noqa: BLE001
            pass
    out = dedupe_copies(sorted(runs.values(), key=lambda r: r.created_at or ""))
    pred = predecessor(rid)
    if follow_predecessors and pred and pred != rid:
        out = wandb_runs(pred, True) + out
    return out


def dedupe_copies(runs: list) -> list:
    """Drop every marin-community/belay-wn run of an arm that is also listed from the source project
    understanding-sam/research-loop-belay-wn under the same id (or <id>-copy), so an arm is read once, from its source:
    wandb_copy.py copies (tagged copied-from-understanding-sam) and rloop's wandb_drain uploads (untagged; a pre-reload
    arm's kept log, which is its finishing attempt only, synced to the drain job's project under the same id)."""
    src = {r.id for r in runs if "/".join(r.path[:2]) == PROJECTS[1]}
    return [r for r in runs if "/".join(r.path[:2]) == PROJECTS[1] or r.id.removesuffix("-copy") not in src]


def spliced_ranges(rid: str) -> list:
    """W&B step ranges of arm `rid` that are an abandoned attempt's (restart into the old run; calc.refused_ranges),
    read from runs/<rid>/stdout.log and every attempt's stdout. The report and readouts drop them, so a spliced arm is
    read from its finishing attempt only (operator 19:45)."""
    if "/" in rid:
        return []
    if rid not in _SPLICE:
        import glob
        text = ""
        for f in [os.path.join(CAMPAIGN, "runs", rid, "stdout.log")] + glob.glob(
                os.path.join(CAMPAIGN, "runs", rid, "attempts", "*", "stdout.log")):
            try:
                with open(f, errors="replace") as fh:
                    text += "\n".join(l for l in fh if "Cowardly refusing" in l) + "\n"
            except OSError:
                pass
        _SPLICE[rid] = refused_ranges(text)
    return _SPLICE[rid]


def run_start(r) -> int | None:
    """First step at which W&B run `r` logged train/loss (None if it logged none, e.g. an eval-only resume)."""
    key = "/".join(r.path)
    if key not in _START:
        _START[key] = None
        # scan_history pages by STEP range (minStep..minStep+page_size), not by rows: page_size=1 on a run resumed at
        # step 27853 made ~27853 empty requests before its first row (warn.py r14003's reference, 2026-12-07)
        for row in r.scan_history(keys=["_step", "train/loss"], page_size=10000):
            _START[key] = int(row["_step"])
            break
    return _START[key]


def starts(runs, per_run) -> list:
    """Start step of each W&B run for calc.stitch. The oldest run with rows replaces nothing, so its start is never
    looked up, nor that of a run without rows (each lookup is one more W&B scan)."""
    out, seen = [], False
    for r, rows in zip(runs, per_run):
        key = "/".join(r.path)
        out.append(run_start(r) if rows and (seen or key in _START) else _START.get(key))
        seen = seen or bool(rows)
    return out


def history(rid: str, keys: list[str], runs=None) -> dict[int, dict]:
    """step -> {key: value} over every W&B run of `rid`, full resolution (scan_history), stitched by calc.stitch."""
    runs = wandb_runs(rid) if runs is None else runs
    per_run = []
    for r in runs:
        rows: dict[int, dict] = {}
        for row in r.scan_history(keys=["_step"] + list(keys), page_size=10000):
            rows.setdefault(int(row["_step"]), {}).update({k: row[k] for k in keys if row.get(k) is not None})
        per_run.append(rows)
        if "train/loss" in keys:
            # the run's start is in the rows just read: no second scan (run_start's)
            started = [s for s, v in rows.items() if "train/loss" in v]
            _START["/".join(r.path)] = min(started) if started else None
    return drop_ranges(stitch(per_run, starts(runs, per_run)), spliced_ranges(rid))


def finishing_every10(rid: str) -> dict:
    """{step k: mean train loss of steps k..k+9} of a done arm's finishing attempt, from runs/<rid>/result.json
    (train_loss_every10); {} if there is none. A from-scratch restart rewrites every step record, so for a spliced arm
    this is the finishing attempt alone (operator, de2bf5c11)."""
    path = os.path.join(CAMPAIGN, "runs", rid, "result.json")
    if "/" in rid or not os.path.exists(path) or ledger().get(rid, {}).get("status") != "done":
        return {}
    try:
        with open(path) as f:
            subs = (json.load(f).get("runs") or {}).values()
    except ValueError:
        return {}
    for sub in subs:
        e = sub.get("train_loss_every10") or {}
        if e:
            return {int(k): float(v) for k, v in e.items()}
    return {}


def series(rid: str, key: str, runs=None) -> tuple[list[int], list[float]]:
    """Sorted (steps, values) of `key`. For train/loss a spliced done arm's dropped ranges are filled from its
    finishing attempt's 10-step means (calc.fill_blocks), as the report does."""
    h = history(rid, [key], runs)
    pts = {s: float(v[key]) for s, v in h.items() if key in v}
    if key == "train/loss":
        pts = fill_blocks(pts, finishing_every10(rid), spliced_ranges(rid))
    steps = sorted(pts)
    return steps, [pts[s] for s in steps]


def sampled(rid: str, keys: list[str], samples: int = 400, runs=None) -> dict[int, dict]:
    """Down-sampled history for many keys (norm logs), stitched like history().

    W&B's sampled history returns only rows holding every requested key, and different loggers write at different
    steps (hidden/norm at 10k-1, wnorm/slice at 10k), so keys are queried in groups by their first two path parts."""
    runs = wandb_runs(rid) if runs is None else runs
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault("/".join(k.split("/")[:2]), []).append(k)
    per_run = []
    for r in runs:
        rows: dict[int, dict] = {}
        for gkeys in groups.values():
            for row in r.history(keys=gkeys, samples=samples, pandas=False):
                rows.setdefault(int(row["_step"]), {}).update({k: row[k] for k in gkeys if row.get(k) is not None})
        per_run.append(rows)
    return drop_ranges(stitch(per_run, starts(runs, per_run)), spliced_ranges(rid))


def _num_steps_from_command(cmd: str) -> int | None:
    m = re.search(r"--num-steps\s+(\d+)", cmd or "")
    return int(m.group(1)) if m else None


def meta(rid: str, runs=None) -> dict:
    """Status, total steps, progress, step time, anneal start and final Paloma for arm `rid`."""
    row = ledger().get(rid, {}) if "/" not in rid else {}
    m = row.get("metrics") or {}
    out = {"rid": rid, "status": row.get("status"), "command": row.get("command", ""), "metrics": m}
    total = m.get("steps")
    if total is None:
        runs = wandb_runs(rid) if runs is None else runs
        for r in reversed(runs):
            try:
                total = r.config.get("trainer", {}).get("trainer", {}).get("num_train_steps")
            except Exception:  # noqa: BLE001
                total = None
            if total:
                break
    if total is None:
        total = _num_steps_from_command(out["command"])
    if total is None and "/" in rid:
        runs = wandb_runs(rid) if runs is None else runs
        last = runs[-1].summary.get("_step") if runs else None
        total = int(last) + 1 if last is not None and runs[-1].state == "finished" else None
    if total is None:
        prog = [p for p in progress_rows(rid) if (p.get("fraction") or 0) > 0.05]
        if prog:
            total = round(prog[-1]["metrics"]["step"] / prog[-1]["fraction"])
    out["steps"] = int(total) if total else None
    out["step_time_s"] = m.get("step_time_s")
    out["anneal_start"] = m.get("matrix_anneal_start")
    out["paloma"] = m.get("paloma_macro_loss")
    out["progress"] = row.get("progress")
    return out


def final_paloma(rid: str, runs=None) -> float | None:
    m = meta(rid, runs)
    if m["paloma"] is not None:
        return float(m["paloma"])
    steps, vals = series(rid, "eval/paloma/macro_loss", runs)
    if steps and m["steps"] and steps[-1] >= m["steps"] - 2:
        return vals[-1]
    return None
