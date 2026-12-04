"""Iris CPU entry point: run the real-trace builder over the pinned pool with durable, resumable writes.

Layout under OUTPUT:
  items/<id>.json  one object per finished item (kept row or a drop record), exclusive create, with run_id
  DONE.json        final counts, written once when scheduling stops
A relay failure is not persisted, so a resumed run retries that item. A resume refuses a different run_id.
"""
from __future__ import annotations

import hashlib
import json

import time
from pathlib import Path

OUTPUT = "s3://marin-rno2a/tmp/ttl=30d/mrcr-real-trace/run4"
BATCH = "mrcr-real-trace-run4"
SLOTS_PER_ENDPOINT = 2  # 12 in flight; chukar's #694 r3b adds 1 per endpoint (peak 3), per shoveler's relay queue
WORKERS = 12
KEPT_TARGET = 100000  # no early stop: the HOURS cap ends the run (items interleave A and B, so both modes stay)
HOURS = 20.0  # 21,919 planned items at ~1,250 items/h needs ~17.5 h; the Iris timeout is 21 h


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decontam_smoke(guard):
    if guard.check(["quav8159 zoov9658 phazz0937 nuezz4708 bavuq0875 sheqq5391"])["hard_reject"]:
        raise RuntimeError("Clean diagnostic rejected")
    words = "alignment and peak calling steps produced chip peaks that disappeared when pfa dsg".split()
    guard.check([" ".join(words[:12])])
    for probe in ("third (one-indexed)", " ".join(words)):
        try:
            guard.check([probe])
        except ValueError as exc:
            if str(exc) != "Pilot decontamination veto":
                raise
        else:
            raise RuntimeError("Protected diagnostic admitted")
    print(json.dumps({"event": "decontam_smoke", "passed": True}), flush=True)


def main(root, output=OUTPUT, *, relay_urls=None, token=None, fs=None, hours=HOURS, kept_target=KEPT_TARGET,
         max_items=None, relay=None):
    """root holds worker.py, relay.py, pool/, and the pinned packet (tokenizer/, b2/index, word-index, decontam.py)."""
    import sys
    root = Path(root)
    sys.path[:0] = [str(root)]
    from transformers import AutoTokenizer
    from decontam import Guard
    from rigging.secrets import require_secret
    from worker import Relay, load_pool, plan_items, plan_rejudge, relay_smoke, run, viewer_row

    if output.startswith("s3://") and not output.startswith("s3://marin-rno2a/tmp/ttl=30d/mrcr-real-trace/"):
        raise ValueError("Unexpected output prefix")
    if fs is None:
        from transport import cw_fs
        fs = cw_fs()
    prefix = output.rstrip("/")
    fs.makedirs(f"{prefix}/items", exist_ok=True)
    pins = {name: digest_file(root / name) for name in ("worker.py", "job.py", "decontam.py")}
    pins.update({f"pool/{p.name}": digest_file(p) for p in sorted((root / "pool").glob("*.jsonl.gz"))})
    pins.update({f"tokenizer/{f}": digest_file(root / "tokenizer" / f) for f in ("tokenizer.json", "chat_template.jinja")})
    run_id = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    print(json.dumps({"event": "start", "run_id": run_id}), flush=True)

    tok = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    guard = Guard(root / "b2/index")
    decontam_smoke(guard)
    pool = load_pool(root / "pool")
    items = plan_items(pool)
    if max_items is not None:
        items = items[:max_items]
    items = plan_rejudge(pool.get("rejudge", [])) + items  # the re-judge stratum runs first (one judge call each)
    print(json.dumps({"event": "plan", "items": len(items), "mode_a": sum(i["mode"] == "A" for i in items),
                      "rejudge": sum(i["mode"] == "R" for i in items)}), flush=True)

    if fs.exists(f"{prefix}/DONE.json"):
        raise RuntimeError("Run already finished")
    done_ids, kept = set(), 0
    for path in fs.glob(f"{prefix}/items/*.json"):
        with fs.open(path, "rb") as stream:
            obj = json.load(stream)
        if obj["run_id"] != run_id:
            raise ValueError("Resume fingerprint mismatch")
        done_ids.add(obj["record"]["id"])
        kept += obj["record"]["mode"] != "R" and "drop" not in obj["record"]
    print(json.dumps({"event": "resume", "done": len(done_ids), "kept": kept}), flush=True)

    if relay is None:
        if relay_urls is None:
            from relay import resolve_live_relay_urls
            relay_urls = resolve_live_relay_urls()
        relay = Relay(relay_urls, token if token is not None else require_secret("GLM_BULK_TOKEN").strip(),
                      slots_per_endpoint=SLOTS_PER_ENDPOINT)
    relay_smoke(relay)
    print(json.dumps({"event": "relay_smoke", "passed": True}), flush=True)

    def persist(rec):
        body = dict(run_id=run_id, record=rec)
        if rec["mode"] != "R" and "drop" not in rec:
            body["row"] = viewer_row(rec, BATCH)
        with fs.open(f"{prefix}/items/{rec['id']}.json", "xb") as stream:
            stream.write(json.dumps(body, ensure_ascii=False).encode())

    counts = run(items, relay, tok, guard, done_ids=done_ids, persist=persist, workers=WORKERS,
                 deadline=time.time() + hours * 3600, kept_target=kept_target, kept_already=kept,
                 log=lambda line: print(line, flush=True))
    finished = len(done_ids) + sum(v for k, v in counts.items() if k != "relay_error") - kept
    summary = dict(run_id=run_id, items_planned=len(items), items_finished=finished, counts=counts)
    with fs.open(f"{prefix}/DONE.json", "xb") as stream:
        stream.write(json.dumps(summary).encode())
    print(json.dumps({"event": "done", **summary}), flush=True)
    if counts["kept"] == 0:
        raise RuntimeError("No kept rows")
    return summary
