# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris CPU job body: answer the frozen task packet on the pinned relays and write one object per task.

Phase 0 grades the frozen calibration rows with the helpfulness judge and writes ``CALIBRATION.json``; the job
stops before generating anything unless the judge separates the known failures from the known passes
(``helpfulness.CALIBRATION_*``).

The launcher (``launch.py``) passes the frozen plan. The job re-checks every pin it can see from inside the
pod: the hash of each ``if_synthesis`` source file, the staged ``tasks.jsonl`` bytes, the model allowlist and
the output prefix, which must be empty (objects are created exclusively, so nothing is overwritten).
Every HTTP request to a relay counts against the plan's call cap.
"""

import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from rigging.secrets import require_secret

from experiments.post_training.if_synthesis import helpfulness
from experiments.post_training.if_synthesis.generate import generate, summarize
from experiments.post_training.if_synthesis.relay import MODELS, Relay
from experiments.post_training.if_synthesis.render import chat_template_kwargs
from experiments.post_training.if_synthesis.run_tasks import load_task

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = "s3://marin-rno2a/tmp/ttl=30d/if694/"
# The six pinned cw-rno2a GLM/DeepSeek relay jobs, as reviewed for #687 (names only; URLs resolve at run time).
RELAY_JOB_PATHS = (
    "/muchanem/glm53-relay-rno2a/glm-5.3",
    "/muchanem/glm53-relay-rno2a-b/glm-5.3",
    "/muchanem/glm53-relay-rno2a-c/glm-5.3",
    "/muchanem/glm53-relay-rno2a-d/glm-5.3",
    "/muchanem/glm53-relay-rno2a-f-20261027T0147Z/glm-5.3",
    "/muchanem/glm53-relay-rno2a-g-20261027T0414Z/glm-5.3",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_hashes() -> dict[str, str]:
    return {p.name: sha256_bytes(p.read_bytes()) for p in sorted(HERE.glob("*.py"))}


def cw_fs():
    """CoreWeave S3 from the job's isolated secrets; inside a pod FSSPEC_S3 already sets the endpoint."""

    options = dict(key=require_secret("CW_KEY_ID"), secret=require_secret("CW_KEY_SECRET"), skip_instance_cache=True)
    if "FSSPEC_S3" not in os.environ:
        options.update(endpoint_url="https://cwobject.com", config_kwargs={"s3": {"addressing_style": "virtual"}})
    return fsspec.filesystem("s3", **options)


def resolve_relay_urls() -> list[str]:
    """Resolve the pinned relay endpoints through the Iris resolver. URLs are never printed."""

    client = getattr(iris_ctx(), "client", None)
    if client is None:
        raise RuntimeError("Iris client context unavailable")
    urls: list[str] = []
    for path in RELAY_JOB_PATHS:
        parts = path.strip("/").split("/")
        try:
            resolved = client.resolver_for_job(JobName.from_string("/" + "/".join(parts[:2]))).resolve(parts[2])
        except Exception:
            continue
        for ep in resolved.endpoints:
            base = ep.url.rstrip("/")
            url = base if base.endswith("/v1") else base + "/v1"
            if url not in urls:
                urls.append(url)
    if not urls:
        raise RuntimeError("No live relay endpoints")
    print(json.dumps({"event": "relays", "endpoints": len(urls)}), flush=True)
    return urls


def check_plan(plan: dict, tasks_bytes: bytes, calibration_bytes: bytes) -> None:
    if source_hashes() != plan["source_hashes"]:
        raise RuntimeError("if_synthesis sources differ from the plan")
    if sha256_bytes(tasks_bytes) != plan["tasks_sha256"]:
        raise RuntimeError("tasks.jsonl differs from the plan")
    if sha256_bytes(calibration_bytes) != plan["calibration_sha256"]:
        raise RuntimeError("calibration.jsonl differs from the plan")
    if tuple(plan["models"]) != MODELS:
        raise RuntimeError("model allowlist differs from the plan")
    if not plan["output"].startswith(OUTPUT_ROOT) or plan["output"].rstrip("/") == OUTPUT_ROOT.rstrip("/"):
        raise RuntimeError("unexpected output prefix")


def calibrate(rows: list[dict], relay) -> dict:
    """Judge every assistant turn of each labelled row; a row is dropped when any turn is."""
    results = []
    for row in rows:
        turns, k = [], 0
        for i, m in enumerate(row["messages"]):
            if m["role"] != "assistant":
                continue
            ok, verdict, problem = helpfulness.judge(relay, row["models"][k], row["messages"][: i + 1])
            turns.append({"keep": ok, "verdict": verdict, "problem": problem})
            k += 1
        results.append(
            {"id": row["id"], "label": row["label"], "dropped": not all(t["keep"] for t in turns), "turns": turns}
        )
    fail_drops = sum(r["dropped"] for r in results if r["label"] == "fail")
    pass_drops = sum(r["dropped"] for r in results if r["label"] == "pass")
    summary = {
        "fail_rows": sum(r["label"] == "fail" for r in results),
        "fail_dropped": fail_drops,
        "pass_rows": sum(r["label"] == "pass" for r in results),
        "pass_dropped": pass_drops,
        "passed": fail_drops >= helpfulness.CALIBRATION_MIN_FAIL_DROPS
        and pass_drops <= helpfulness.CALIBRATION_MAX_PASS_DROPS,
    }
    return {"summary": summary, "rows": results}


def run(plan: dict, plan_sha256: str, *, fs=None, relay=None) -> dict:
    fs = fs or cw_fs()
    prefix = plan["output"].rstrip("/")
    if fs.exists(prefix) and fs.find(prefix):
        raise RuntimeError("output prefix is not empty")
    with fs.open(plan["tasks_uri"], "rb") as f:
        tasks_bytes = f.read()
    with fs.open(plan["calibration_uri"], "rb") as f:
        calibration_bytes = f.read()
    check_plan(plan, tasks_bytes, calibration_bytes)
    tasks = [load_task(json.loads(line)) for line in tasks_bytes.decode().splitlines()]
    if relay is None:
        relay = Relay(
            resolve_relay_urls(),
            require_secret("GLM_BULK_TOKEN").strip(),
            slots_per_endpoint=plan["slots_per_endpoint"],
            call_cap=plan["call_cap"],
        )
    with fs.open(f"{prefix}/PLAN.json", "xb") as f:
        f.write(json.dumps({"plan_sha256": plan_sha256, "plan": plan}, indent=1).encode())
    print(json.dumps({"event": "start", "plan_sha256": plan_sha256, "tasks": len(tasks)}), flush=True)

    calibration = calibrate([json.loads(line) for line in calibration_bytes.decode().splitlines()], relay)
    with fs.open(f"{prefix}/CALIBRATION.json", "xb") as f:
        f.write(json.dumps(calibration, indent=1).encode())
    print(json.dumps({"event": "calibration", **calibration["summary"]}), flush=True)
    if not calibration["summary"]["passed"]:
        raise RuntimeError("helpfulness judge failed calibration; no tasks generated")

    records, lock, counts, started = [], threading.Lock(), Counter(), time.time()

    def work(task):
        rec = generate(task, relay, k=plan["k"])
        if "drop" not in rec:
            rec["chat_template_kwargs"] = chat_template_kwargs(rec["id"])
        with fs.open(f"{prefix}/items/{task.id}.json", "xb") as f:
            f.write(json.dumps(rec, ensure_ascii=False).encode())
        with lock:
            records.append(rec)
            counts["kept" if "drop" not in rec else "dropped"] += 1
            if len(records) % 25 == 0:
                print(
                    json.dumps({"event": "progress", **counts, "calls": relay.calls, "s": int(time.time() - started)}),
                    flush=True,
                )

    with ThreadPoolExecutor(plan["workers"]) as pool:
        list(pool.map(work, tasks))
    summary = {"plan_sha256": plan_sha256, "relay_requests": relay.calls, **summarize(records)}
    with fs.open(f"{prefix}/DONE.json", "xb") as f:
        f.write(json.dumps(summary, indent=1).encode())
    print(
        json.dumps({"event": "done", "tasks": summary["tasks"], "kept": summary["kept"], "relay_requests": relay.calls}),
        flush=True,
    )
    return summary
