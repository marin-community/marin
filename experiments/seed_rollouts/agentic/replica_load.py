# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report every teacher replica's live vLLM queue depth in the job's own region.

The production routing names (``/serve/teacher-*``) resolve to one replica each, so a single
request cannot show whether a fleet has an idle replica. This probe resolves every registered
instance behind each name and reads that replica's Prometheus counters directly.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name teacher-load-rno2a \
      --cpu 1 --memory 4GB --priority interactive --no-wait \
      -- uv run --no-sync python experiments/seed_rollouts/agentic/replica_load.py
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import httpx
from iris.client.client import iris_ctx

PREFIX = "/serve/teacher"
NAMES = (
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "prompt_tokens_total",
    "generation_tokens_total",
)


def measure(endpoint) -> dict:
    """One replica's parsed counters, keyed by its serving address."""
    address = endpoint.address.rstrip("/")
    if not address.startswith(("http://", "https://")):
        address = f"http://{address}"
    row = {"name": endpoint.name, "task": endpoint.task_id, "address": address}
    try:
        response = httpx.get(f"{address}/metrics", timeout=25)
        response.raise_for_status()
    except httpx.HTTPError as error:
        return {**row, "error": type(error).__name__}
    row["models"] = sorted(set(re.findall(r'model_name="([^"]+)"', response.text)))
    for name in NAMES:
        values = re.findall(rf"^vllm:{name}(?:\{{[^}}]*\}})?\s+([\d.eE+\-]+)\s*$", response.text, re.M)
        if values:
            row[name] = round(sum(map(float, values)), 3)
    return row


def main() -> None:
    endpoints = iris_ctx().client.list_endpoints(PREFIX)
    replicas = {(endpoint.name, endpoint.address): endpoint for endpoint in endpoints}
    with ThreadPoolExecutor(max_workers=8) as workers:
        for row in workers.map(measure, replicas.values()):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
