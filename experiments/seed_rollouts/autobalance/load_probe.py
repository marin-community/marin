# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure per-replica load behind every teacher alias, over a window, in the job's own region.

One read is misleading: an idle worker can be between shards, and a busy one can be briefly drained
while it packs a finished shard. This probe samples every registration of every ``/serve/teacher*`` alias
several times and reports per-replica means, so a routing change can be compared before and after on the
same window length.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name autobalance-load \
      --cpu 1 --memory 4GB --priority interactive --no-wait \
      -- uv run --no-sync python -c "$(cat autobalance/load_probe.py)" --samples 12 --interval 10

Each `--json` line is one sample; the final line per alias is its summary. Read-only.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx
from iris.client.client import iris_ctx

PREFIX = "/serve/teacher"
NAMES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


def measure(endpoint) -> dict:
    """One replica's parsed counters, keyed by its serving address."""
    address = endpoint.address.rstrip("/")
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    row = {"name": endpoint.name, "task": endpoint.task_id, "address": address}
    try:
        response = httpx.get(f"{address}/metrics", timeout=15)
        response.raise_for_status()
    except httpx.HTTPError as error:
        return {**row, "error": type(error).__name__}
    for name in NAMES:
        values = re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})?\s+([\d.eE+\-]+)\s*$", response.text, re.M)
        if values:
            row[name] = round(sum(map(float, values)), 3)
    return row


def sample(endpoints) -> list[dict]:
    replicas = {(endpoint.name, endpoint.address): endpoint for endpoint in endpoints}
    with ThreadPoolExecutor(max_workers=8) as workers:
        return list(workers.map(measure, replicas.values()))


def summarize(samples: list[dict]) -> list[dict]:
    """Per-replica means over the window plus a per-alias imbalance figure."""
    by_replica: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    failures: dict[tuple[str, str], int] = defaultdict(int)
    tasks: dict[tuple[str, str], str] = {}
    for row in samples:
        key = (row["name"], row["address"])
        tasks[key] = row.get("task", "")
        if "error" in row:
            failures[key] += 1
            continue
        for field in NAMES:
            by_replica[key][field].append(row.get(field, 0.0))
    replicas: dict[str, list[dict]] = defaultdict(list)
    for (alias, address), fields in sorted(by_replica.items()):
        entry = {
            "name": alias,
            "task": tasks[(alias, address)],
            "address": address,
            "samples": len(fields["num_requests_running"]),
            "failures": failures[(alias, address)],
            "running_mean": round(sum(fields["num_requests_running"]) / max(len(fields["num_requests_running"]), 1), 2),
            "running_max": max(fields["num_requests_running"], default=0.0),
            "waiting_mean": round(sum(fields["num_requests_waiting"]) / max(len(fields["num_requests_waiting"]), 1), 2),
            "kv_max": max(fields["kv_cache_usage_perc"], default=0.0),
        }
        replicas[alias].append(entry)
    summaries = []
    for alias, entries in sorted(replicas.items()):
        means = [entry["running_mean"] for entry in entries]
        summaries.append(
            {
                "name": alias,
                "replicas": len(entries),
                "running_total_mean": round(sum(means), 2),
                "running_spread": round(max(means) - min(means), 2) if means else 0.0,
                "waiting_total_mean": round(sum(entry["waiting_mean"] for entry in entries), 2),
                "replicas_zero": sum(1 for mean in means if mean == 0),
                "detail": entries,
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1, help="number of reads of every replica")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between reads")
    args = parser.parse_args()
    endpoints = iris_ctx().client.list_endpoints(PREFIX)
    samples: list[dict] = []
    for index in range(args.samples):
        rows = sample(endpoints)
        samples.extend(rows)
        if index < args.samples - 1:
            time.sleep(args.interval)
    for summary in summarize(samples):
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
