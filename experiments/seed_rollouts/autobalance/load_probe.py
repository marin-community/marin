# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure per-replica load behind every teacher alias, over a window, in the job's own region.

One read is misleading: an idle worker can be between shards, and a busy one can be briefly drained
while it packs a finished shard. This probe samples every registration of every ``/serve/teacher*`` alias
several times and prints one summary line per alias with per-replica means, so a routing change can be
compared before and after on the same window length.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name autobalance-load \
      --cpu 1 --memory 4GB --priority interactive --no-wait \
      -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/load_probe.py)" \
         --samples 12 --interval 10

Read-only.
"""

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import httpx
from iris.client.client import iris_ctx
from marin.inference.metrics import gauge_sum

PREFIX = "/serve/teacher"
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV_USAGE = "vllm:kv_cache_usage_perc"


@dataclass(frozen=True)
class ReplicaSummary:
    """One replica's window means."""

    task: str
    address: str
    samples: int
    failures: int
    running_mean: float
    running_max: float
    waiting_mean: float
    kv_max: float


@dataclass(frozen=True)
class AliasSummary:
    """One alias's replicas and how unevenly the window spread load across them."""

    name: str
    replicas: int
    running_total_mean: float
    running_spread: float
    waiting_total_mean: float
    replicas_zero: int
    detail: list[ReplicaSummary]


@dataclass(frozen=True)
class ReplicaSample:
    """One replica's identity and its gauges at one read."""

    alias: str
    task: str
    address: str
    running: float | None
    waiting: float | None
    kv_usage: float | None
    error: str | None


def measure(endpoint) -> ReplicaSample:
    """Read one registration's own vLLM gauges."""
    address = endpoint.address.rstrip("/")
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    try:
        response = httpx.get(f"{address}/metrics", timeout=15)
        response.raise_for_status()
    except httpx.HTTPError as error:
        return ReplicaSample(endpoint.name, endpoint.task_id, address, None, None, None, type(error).__name__)
    return ReplicaSample(
        alias=endpoint.name,
        task=endpoint.task_id,
        address=address,
        running=gauge_sum(response.text, RUNNING),
        waiting=gauge_sum(response.text, WAITING),
        kv_usage=gauge_sum(response.text, KV_USAGE),
        error=None,
    )


def sample(endpoints) -> list[ReplicaSample]:
    replicas = {(endpoint.name, endpoint.address): endpoint for endpoint in endpoints}
    with ThreadPoolExecutor(max_workers=8) as workers:
        return list(workers.map(measure, replicas.values()))


def summarize(samples: list[ReplicaSample]) -> list[AliasSummary]:
    """Per-replica means over the window plus a per-alias spread figure."""
    readings: dict[tuple[str, str], list[ReplicaSample]] = defaultdict(list)
    for row in samples:
        readings[(row.alias, row.address)].append(row)
    per_alias: dict[str, list[ReplicaSummary]] = defaultdict(list)
    for (alias, _address), rows in sorted(readings.items()):
        answered = [row for row in rows if row.error is None]
        count = len(answered)

        def mean(values: list[float]) -> float:
            return round(sum(values) / len(values), 2) if values else 0.0

        per_alias[alias].append(
            ReplicaSummary(
                task=rows[0].task,
                address=rows[0].address,
                samples=len(rows),
                failures=len(rows) - count,
                running_mean=mean([row.running or 0.0 for row in answered]),
                running_max=max((row.running or 0.0 for row in answered), default=0.0),
                waiting_mean=mean([row.waiting or 0.0 for row in answered]),
                kv_max=max((row.kv_usage or 0.0 for row in answered), default=0.0),
            )
        )
    summaries = []
    for alias, entries in sorted(per_alias.items()):
        means = [entry.running_mean for entry in entries]
        summaries.append(
            AliasSummary(
                name=alias,
                replicas=len(entries),
                running_total_mean=round(sum(means), 2),
                running_spread=round(max(means) - min(means), 2) if means else 0.0,
                waiting_total_mean=round(sum(entry.waiting_mean for entry in entries), 2),
                replicas_zero=sum(1 for value in means if value == 0),
                detail=entries,
            )
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1, help="number of reads of every replica")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between reads")
    args = parser.parse_args()
    endpoints = iris_ctx().client.list_endpoints(PREFIX)
    samples: list[ReplicaSample] = []
    for index in range(args.samples):
        samples.extend(sample(endpoints))
        if index < args.samples - 1:
            time.sleep(args.interval)
    for summary in summarize(samples):
        print(json.dumps(asdict(summary)), flush=True)


if __name__ == "__main__":
    main()
