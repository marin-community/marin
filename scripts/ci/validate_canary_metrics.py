# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canary ferry regression gate: validate training metrics against thresholds.

Reads tracker_metrics.jsonl from the canary ferry's output directory (GCS for
the TPU lane, CoreWeave object storage for the GPU lane) and checks final
metrics against coarse thresholds. Exits non-zero if any threshold is breached.
Intended to run as a post-training step in the marin-canary-ferry GitHub Actions
workflow.

Thresholds are deliberately loose — they catch total failures (job hung,
loss exploded, zero throughput) not quality regressions. Tighten after
calibrating from several successful MoE canary runs.
"""

import json
import operator
import os
import sys
import time
from collections.abc import Callable

import wandb
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.ferries.canary_ferry import build


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "")
    return float(raw) if raw else default


def _min_steps() -> float:
    return _env_float("CANARY_MIN_STEPS", 200)


def _thresholds() -> list[tuple[str, str, Callable[[float, float], bool], float]]:
    return [
        ("_step", "Steps completed", operator.ge, _min_steps()),
        ("train/loss", "Final loss", operator.le, _env_float("CANARY_MAX_LOSS", 8.0)),
    ]


def resolve_canary_output_path() -> str:
    """Resolve the canary ferry's output path from its lazy checkpoint.

    GCS canaries write to a region-selected temporary bucket, so validation reads
    the same object key through ``mirror://``. S3 pins keep their absolute path.
    """
    output_path = StoragePath(build().path("mirror://"))
    if output_path.scheme != "gs":
        return str(output_path)
    return str(StoragePath(scheme="mirror", segments=output_path.segments, rooted=False))


METRICS_FILENAME = "tracker_metrics.jsonl"


def read_metrics_text(output_path: str) -> str:
    """Read the raw contents of tracker_metrics.jsonl."""
    return (StoragePath(output_path) / METRICS_FILENAME).read_text()


def read_summary(output_path: str) -> dict:
    """Read the summary dict from tracker_metrics.jsonl."""
    record = json.loads(read_metrics_text(output_path).strip())
    return record["summary"]


def lookup_metric(summary: dict, key: str):
    """Look up a slash-separated metric key in a potentially nested dict."""
    parts = key.split("/")
    current = summary
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return summary.get(key)
    return current


def validate_metrics(summary: dict) -> list[tuple[str, float | None, float, bool]]:
    """Returns (display_name, actual_value, threshold, passed) per metric."""
    results = []
    for summary_key, display_name, check, threshold in _thresholds():
        actual = lookup_metric(summary, summary_key)
        if actual is None:
            results.append((display_name, None, threshold, False))
        else:
            actual = float(actual)
            passed = check(actual, threshold)
            results.append((display_name, actual, threshold, passed))
    return results


def print_report(results: list[tuple[str, float | None, float, bool]]) -> None:
    print(f"\n{'Metric':<20} {'Actual':>12} {'Threshold':>12} {'Status':>8}")
    print("-" * 56)
    for display_name, actual, threshold, passed in results:
        actual_str = f"{actual:.4f}" if actual is not None else "MISSING"
        status = "PASS" if passed else "FAIL"
        print(f"{display_name:<20} {actual_str:>12} {threshold:>12.4f} {status:>8}")
    print()


# W&B ingests history a little after the job exits; give it this long to catch up.
WANDB_HISTORY_WAIT_SECONDS = 180
WANDB_POLL_SECONDS = 15


def check_wandb_history(path: str, min_steps: float) -> str | None:
    """Return a problem description unless the W&B run at ``path`` logged history through ``min_steps``.

    ``tracker_metrics.jsonl`` is written by the trainer, so it can pass while W&B holds
    no history. Polls for up to ``WANDB_HISTORY_WAIT_SECONDS`` for ingestion to catch up.
    Only a finished run passes: a run still running after the job exits, or one that
    crashed, may hold partial history.
    """
    api = wandb.Api(timeout=60)
    deadline = time.monotonic() + WANDB_HISTORY_WAIT_SECONDS
    while True:
        try:
            run = api.run(path)
        except (wandb.errors.CommError, ValueError) as e:  # what wandb raises for a missing run
            return f"Could not read W&B run {path}: {e}"
        last_step = run.lastHistoryStep
        if last_step >= min_steps and run.state == "finished":
            print(f"W&B run {path}: state={run.state}, last history step {last_step}")
            return None
        if time.monotonic() >= deadline:
            return (
                f"W&B run {path} has state={run.state} and last history step {last_step} "
                f"(need >= {min_steps:g}); the trainer's W&B upload was lost."
            )
        time.sleep(WANDB_POLL_SECONDS)
        api.flush()


def report_lost_wandb_history(message: str, output_path: str) -> None:
    """Warn that the canary's W&B history was lost, without failing the canary.

    The loss is a W&B upload problem, not a training regression, so it raises a GitHub
    warning annotation instead of an alert. It saves ``tracker_metrics.jsonl`` to
    ``CANARY_METRICS_COPY_DIR``, because the canary output directory expires after a day,
    and sets the step output ``wandb_history_lost=true`` so the workflow collects the
    job's diagnostics.
    """
    print(f"::warning title=Canary W&B history lost::{message}")
    copy_dir = os.environ.get("CANARY_METRICS_COPY_DIR")
    if copy_dir:
        os.makedirs(copy_dir, exist_ok=True)
        with open(os.path.join(copy_dir, METRICS_FILENAME), "w") as f:
            f.write(read_metrics_text(output_path))
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            f.write("wandb_history_lost=true\n")


def _wandb_run_path() -> str | None:
    """The canary's W&B run path, or None when this is not a CI canary run (no RUN_ID)."""
    run_id = os.environ.get("RUN_ID")
    if not run_id:
        return None
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("RUN_ID is set but WANDB_API_KEY is not; cannot check the canary's W&B history.")
    # Without WANDB_ENTITY, wandb.Api resolves the API key's default entity, as wandb.init does.
    parts = [os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT", "marin"), run_id]
    return "/".join(p for p in parts if p)


def main():
    # The GPU lane's output lives on CoreWeave object storage; this configures
    # s3:// access from CW_KEY_* when they are present (no-op on the GCS lane).
    configure_coreweave_s3()

    output_path = resolve_canary_output_path()
    print(f"Canary output path: {output_path}")

    summary = read_summary(output_path)
    results = validate_metrics(summary)
    print_report(results)

    if any(not passed for _, _, _, passed in results):
        print("FAILED: One or more metrics breached thresholds.")
        sys.exit(1)

    wandb_path = _wandb_run_path()
    if wandb_path is None:
        print("Skipping the W&B history check: RUN_ID is not set.")
    elif (wandb_error := check_wandb_history(wandb_path, _min_steps())) is not None:
        report_lost_wandb_history(wandb_error, output_path)
    print("PASSED: All metrics within thresholds.")


if __name__ == "__main__":
    main()
