# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-worker vLLM load for one teacher alias, from the regional Finelog `marin-cw` view.

A brokered alias registers only its proxy under ``/serve/teacher-*``; its workers are separate jobs, so
``/metrics`` on the alias cannot show per-worker KV pressure. This probe reads ``telemetry_v1.vllm`` per
worker instead, and reports the window mean and max for running, waiting and KV usage, plus the spread.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 1 --memory 4GB \
      --priority interactive --enable-extra-resources --no-wait --secret-behavior isolate \
      -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/worker_probe.py)" \
         --model teacher-hy4-nvfp4-h100 --minutes 10

Read-only.
"""

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass

from finelog.client.log_client import LogClient
from iris.client.client import iris_ctx

RUNNING = "num_requests_running"
WAITING = "num_requests_waiting"
KV_USAGE = "kv_cache_usage_perc"
WINDOW_MS = 10 * 60 * 1000


@dataclass(frozen=True)
class WorkerReading:
    """One worker's load over the window."""

    job_id: str
    samples: int
    running_mean: float
    running_max: float
    waiting_mean: float
    waiting_max: float
    kv_mean: float
    kv_max: float


def read_workers(client: LogClient, model: str, *, minutes: int) -> list[WorkerReading]:
    now_ms = int(time.time() * 1000)
    window = max(minutes, 1) * 60 * 1000
    rows = client.query(
        f"""
        SELECT job_id, name, avg(value) AS mean, max(value) AS peak, count(*) AS samples
        FROM "telemetry_v1.vllm"
        WHERE timestamp_ms >= {now_ms - window}
          AND json_get(attributes_json, 'model_name') = '{model}'
          AND name IN ('{RUNNING}', '{WAITING}', '{KV_USAGE}')
        GROUP BY job_id, name
        """
    ).to_pylist()
    readings: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in rows:
        readings[row["job_id"]][row["name"]] = {
            "mean": float(row["mean"] or 0.0),
            "peak": float(row["peak"] or 0.0),
            "samples": float(row["samples"] or 0.0),
        }
    return [
        WorkerReading(
            job_id=job_id,
            samples=int(values.get(RUNNING, {}).get("samples", 0)),
            running_mean=round(values.get(RUNNING, {}).get("mean", 0.0), 2),
            running_max=round(values.get(RUNNING, {}).get("peak", 0.0), 2),
            waiting_mean=round(values.get(WAITING, {}).get("mean", 0.0), 2),
            waiting_max=round(values.get(WAITING, {}).get("peak", 0.0), 2),
            kv_mean=round(values.get(KV_USAGE, {}).get("mean", 0.0), 3),
            kv_max=round(values.get(KV_USAGE, {}).get("peak", 0.0), 3),
        )
        for job_id, values in sorted(readings.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="the alias's vLLM model_name label")
    parser.add_argument("--minutes", type=int, default=10, help="trailing window in minutes")
    parser.add_argument("--log-server-url", default=None, help="Finelog URL; defaults to /system/log-server")
    args = parser.parse_args()
    url = args.log_server_url or _log_server_url()
    client = LogClient.connect(url, timeout_ms=60_000)
    try:
        readings = read_workers(client, args.model, minutes=args.minutes)
    finally:
        client.close()
    for reading in readings:
        print(json.dumps(asdict(reading)), flush=True)
    means = [reading.running_mean for reading in readings]
    print(
        json.dumps(
            {
                "model": args.model,
                "workers": len(readings),
                "running_mean_total": round(sum(means), 2),
                "running_spread": round(max(means) - min(means), 2) if means else 0.0,
                "kv_max": max((reading.kv_max for reading in readings), default=0.0),
                "waiting_mean_total": round(sum(reading.waiting_mean for reading in readings), 2),
            }
        ),
        flush=True,
    )


def _log_server_url() -> str:
    for instance in iris_ctx().client.list_endpoint_instances("/system/log-server"):
        return instance.address
    raise RuntimeError("No /system/log-server endpoint registered")


if __name__ == "__main__":
    main()
