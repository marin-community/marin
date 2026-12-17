# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit shard jobs that run the math_tir teacher rollouts.

Each shard is one Iris root job on cw-rno2a at interactive priority with no deadline. The commit
that produced the code travels in the job environment, so every recorded rollout names it.
"""

import argparse
import subprocess
from pathlib import Path

from shellbox.deployment import DAYTONA_EGRESS

CLUSTER = "marin"
TARGET = "cw-rno2a"
COMMIT = "MATHTIR_ROLLOUT_COMMIT"
SECRET_REFS = ("secret/tasks/users/me/daytona",)


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2]
    ).stdout.strip()


def submit(
    *,
    tag: str,
    shard_index: int,
    shard_count: int,
    concurrency: int,
    limit: int | None,
    tries_root: str | None,
    retry_infra: bool,
    endpoint_prefix: str | None,
) -> str:
    name = f"mathtir-rollouts-{tag}-s{shard_index}"
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        f"--cluster={CLUSTER}",
        "job",
        "run",
        "--no-wait",
        f"--target-cluster={TARGET}",
        "--priority",
        "interactive",
        "--cpu",
        "4",
        "--memory",
        "16GB",
        "--disk",
        "64GB",
        "--enable-extra-resources",
        "--extra",
        "daytona",
        "--secret-behavior",
        "isolate",
        "--egress-policy",
        "EGRESS_POLICY_ALLOWLIST",
        "--tracking-category",
        "evaluation",
        f"--job-name={name}",
        f"--description=math_tir teacher rollouts shard {shard_index}/{shard_count}",
        "-e",
        COMMIT,
        head_commit(),
    ]
    for destination in DAYTONA_EGRESS:
        command.extend(["--egress-allow", destination])
    for reference in SECRET_REFS:
        command.extend(["--secret-ref", reference])
    command.extend(
        [
            "--",
            "python",
            "-m",
            "experiments.mathtir_teacher_rollouts.run",
            "--shard-index",
            str(shard_index),
            "--shard-count",
            str(shard_count),
            "--concurrency",
            str(concurrency),
        ]
    )
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if tries_root:
        command.extend(["--tries-root", tries_root])
    if retry_infra:
        command.append("--retry-infra")
    if endpoint_prefix:
        command.extend(["--endpoint-prefix", endpoint_prefix])
    subprocess.run(command, check=True)
    return name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--only-shard", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tries-root", default=None)
    parser.add_argument("--retry-infra", action="store_true")
    parser.add_argument("--endpoint-prefix", default=None)
    args = parser.parse_args()
    indices = [args.only_shard] if args.only_shard is not None else list(range(args.shards))
    for index in indices:
        name = submit(
            tag=args.tag,
            shard_index=index,
            shard_count=args.shards,
            concurrency=args.concurrency,
            limit=args.limit,
            tries_root=args.tries_root,
            retry_infra=args.retry_infra,
            endpoint_prefix=args.endpoint_prefix,
        )
        print(f"submitted {name}", flush=True)


if __name__ == "__main__":
    main()
