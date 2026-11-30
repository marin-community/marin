# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen Snowball 64K AgentX benchmark against a running server."""

import argparse
import json
import logging
from pathlib import Path

from iris.runtime import telemetry as iris_telemetry
from rigging import telemetry
from rigging.telemetry.serialization import EventBody

from experiments.evaluation.knotmeter.artifacts import (
    CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH,
    PROFILE_EXPORT_RELATIVE_PATH,
    read_record,
    retain_profile_results,
)
from experiments.evaluation.knotmeter.processes import run_logged
from experiments.evaluation.knotmeter.recipe import (
    SERIES_PATH,
    SERVER_PORT,
    benchmark_command,
    load_series,
    workload_environment,
)
from experiments.evaluation.knotmeter.workload import check_native_cache, restore_workload

logger = logging.getLogger(__name__)


def _record_profile_metrics(output: Path, results_uri: str, archive_sha256: str) -> None:
    export = json.loads((output / PROFILE_EXPORT_RELATIVE_PATH).read_text())
    metrics: dict[str, str | int | float] = {"results_uri": results_uri, "archive_sha256": archive_sha256}
    for field, metric, statistic in (
        ("output_tokens_per_second", "output_token_throughput", "avg"),
        ("ttft_p90_ms", "time_to_first_token", "p90"),
        ("request_error_percent", "request_error_rate", "avg"),
    ):
        value = export.get(metric, {}).get(statistic)
        if isinstance(value, (int, float)):
            metrics[field] = value
    if "request_error_percent" not in metrics and export.get("error_summary") == []:
        if export.get("request_count", {}).get("avg", 0) > 0:
            metrics["request_error_percent"] = 0.0
    logger.info("AgentX profile metrics %s", json.dumps(metrics, sort_keys=True))
    telemetry.event("agentx.profile.metrics", EventBody(metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, help="Receipt from the CPU workload preparation")
    parser.add_argument("--url", default=f"http://127.0.0.1:{SERVER_PORT}")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results-store", help="FineStore URI for the bounded profiler exports")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    logging.basicConfig(level=logging.INFO)
    iris_telemetry.configure("agentx")
    series = load_series()
    bundle = args.output / "bundle"
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = read_record(args.workload)
    restore_workload(receipt, bundle, series=series)
    check_native_cache(bundle, SERIES_PATH, args.output / "workload-check.log")
    config = {
        "archive_sha256": receipt["archive_sha256"],
        "concurrency": args.concurrency,
        "series": json.dumps(series, sort_keys=True),
    }
    logger.info("AgentX profile config %s", json.dumps(config, sort_keys=True))
    telemetry.event("agentx.profile.config", EventBody(config))
    run_logged(
        benchmark_command(series, args.concurrency, args.url, args.output / "aiperf_artifacts"),
        workload_environment(bundle, series),
        args.output / "agentx.log",
        timeout=series["warmup_grace_period"] + series["duration"] + 300,
        sample=args.output / CLIENT_RESOURCE_SAMPLES_RELATIVE_PATH,
    )
    results_uri = args.results_store or str(args.output / "results.finestore")
    retain_profile_results(args.output, results_uri)
    _record_profile_metrics(args.output, results_uri, receipt["archive_sha256"])


if __name__ == "__main__":
    main()
