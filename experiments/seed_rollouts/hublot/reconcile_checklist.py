# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continuously compare the production checklist with a fresh read in its region."""

import argparse
import json
import logging
import time
from typing import Any

import httpx
from connectrpc.errors import ConnectError
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info

from experiments.seed_rollouts.hublot.checklist import STATES

logger = logging.getLogger(__name__)
ALERT_FRACTION = 0.005
CHECK_INTERVAL = 120


def _count_distance(display: dict[str, int], source: dict[str, int]) -> int:
    differences = [display.get(state, 0) - source.get(state, 0) for state in STATES]
    # A shard that moved categories contributes a subtraction and an addition.
    return max(
        sum(max(delta, 0) for delta in differences),
        sum(max(-delta, 0) for delta in differences),
        *(abs(display.get(key, 0) - source.get(key, 0)) for key in ("remaining", "leased", "total")),
    )


def reconcile(display: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Compare dashboard rollups as well as the status and lease of every shard."""
    if display["status"] != "fresh" or source["status"] != "fresh":
        return {"alert": True, "display_status": display["status"], "source_status": source["status"]}
    displayed, authoritative = display["shards"], source["shards"]
    shard_ids = displayed.keys() | authoritative.keys()
    shard_mismatches = sum(displayed.get(shard) != authoritative.get(shard) for shard in shard_ids)
    totals_mismatches = _count_distance(display["totals"], source["totals"])
    group_mismatches = []
    for group in ("teachers", "sources"):
        actual, expected = display[group], source[group]
        group_mismatches.append(
            sum(_count_distance(actual.get(key, {}), expected.get(key, {})) for key in actual.keys() | expected.keys())
        )
    mismatches = max(shard_mismatches, totals_mismatches, *group_mismatches)
    fraction = mismatches / max(1, len(authoritative))
    return {
        "alert": fraction > ALERT_FRACTION,
        "fraction": fraction,
        "mismatches": mismatches,
        "shards": len(authoritative),
        "display_as_of": display["as_of"],
        "source_as_of": source["as_of"],
        "display_totals": display["totals"],
        "source_totals": source["totals"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Iris name of the canonical Hublot endpoint")
    parser.add_argument("--once", action="store_true", help="Reconcile one production read")
    args = parser.parse_args()
    info = get_job_info()
    if info is None or info.worker_region != "RNO2A":
        raise RuntimeError("Checklist reconciliation must run in the Hublot region")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    iris = iris_ctx().client
    with httpx.Client(timeout=150) as client:
        while True:
            started = time.monotonic()
            try:
                address = iris.resolve_endpoint(args.endpoint).rstrip("/")
                source = client.get(f"{address}/api/checklist/source").raise_for_status().json()
                display = (
                    client.get(f"{address}/api/checklist", params={"include_shards": "true"}).raise_for_status().json()
                )
                report = reconcile(display, source)
            except (ConnectError, httpx.HTTPError, KeyError, ValueError) as exc:
                report = {"alert": True, "source_error": type(exc).__name__}
            if report["alert"]:
                logger.error("CHECKLIST_RECONCILE_ALERT %s", json.dumps(report, sort_keys=True))
            else:
                logger.info("CHECKLIST_RECONCILE_OK %d %s", int(time.time()), json.dumps(report, sort_keys=True))
            if args.once:
                raise SystemExit(int(report["alert"]))
            time.sleep(max(0, CHECK_INTERVAL - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
