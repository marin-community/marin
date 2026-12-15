# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a frozen 64-GB200 Mochi benchmark results.json against the warm full-context PPO target."""

import json
import math
from typing import TextIO

import click

from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.replay_online import (
    CAPTURE_GROUPS,
    CONTEXT_LENGTH,
    RESPONSE_LENGTH,
    SAMPLES_PER_GROUP,
)

ARCHIVE_SHA256 = "01344eca1636c95b6013a7cfbf8e94e3e32b1f774d64b05707fe8cc24d487cd3"
TOKENS_SHA256 = "06ff034243400fd950f45a643cf40c361d784c02c3181250a7802276c8301927"
TARGET = 145_000
_ROWS = CAPTURE_GROUPS * SAMPLES_PER_GROUP


def warm_throughput(result: dict) -> tuple[int, float]:
    """Return the warm sample count and aggregate input tokens per synchronized learner second."""
    if (
        result["workload"] != "capture"
        or result["objective"] != "ppo"
        or result["gpu_count"] != 64
        or result["gpu_variant"] != "GB200"
        or not isinstance(result["profile_last_update"], bool)
        or result["export_id"] != MOCHI_EXPORT_ID
        or result["bank_sha256"] != ARCHIVE_SHA256
    ):
        raise ValueError("Expected the pinned Mochi PPO capture on 64 GB200s")

    updates = result["updates"]
    for step, row in enumerate(updates, start=1):
        passes, rows, width = row["packed_shape"]
        if (
            row["step"] != step
            or row["input_step"] != step
            or row["token_sha256"] != TOKENS_SHA256
            or rows < 1
            or rows != result["microbatch_rows"]
            or passes * rows != _ROWS
            or width != CONTEXT_LENGTH
            or row["longest_document"] != CONTEXT_LENGTH
            or row["nonpadding"] != _ROWS * CONTEXT_LENGTH
            or row["targets"] != _ROWS * RESPONSE_LENGTH
            or row["dropped"] != 0
            or not 0 < row["update_seconds"] < math.inf
        ):
            raise ValueError(f"Invalid full-context update {step}")

    warm = updates[1:-1] if result["profile_last_update"] else updates[1:]
    if not warm:
        raise ValueError("No unprofiled updates after warm-up")
    return len(warm), sum(row["nonpadding"] for row in warm) / sum(row["update_seconds"] for row in warm)


@click.command(help=__doc__)
@click.argument("receipt", type=click.File("r"))
@click.option("--gpu-variant", help="GPU variant from the launch record when absent from results.json.")
def main(receipt: TextIO, gpu_variant: str | None) -> None:
    try:
        result = json.load(receipt)
        if not isinstance(result, dict):
            raise ValueError("Expected a results.json object")
        if gpu_variant is not None and result.setdefault("gpu_variant", gpu_variant) != gpu_variant:
            raise ValueError("GPU variant disagrees with the receipt")
        count, rate = warm_throughput(result)
        click.echo(f"{result['run']} top_k={result['top_k']} warm_updates={count} input_tokens_per_second={rate:.2f}")
    except (KeyError, TypeError, ValueError) as exc:
        raise click.UsageError(f"Invalid benchmark result: {exc}") from exc
    if rate < TARGET:
        raise click.ClickException(f"Below {TARGET:,} input tokens/s")


if __name__ == "__main__":
    main()
