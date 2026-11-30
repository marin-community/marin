# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit sized Iris drivers over stable SHA256 proposal-key buckets.

``--drivers N`` partitions 4096 buckets evenly; ``--driver-range a:b`` launches only that
half-open range of driver indices. To resize the last quarter of 32 drivers to 16, cancel
24:32 and launch ``--drivers 64 --driver-range 48:64`` under a new job prefix.
"""

import argparse
import logging
import os
import subprocess
from collections.abc import Mapping
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

BUCKETS = 4096
"""Fixed bucket count passed via ``--buckets`` so each proposal keeps its bucket across relaunches."""
REQUIRED_SECRETS = ("CW_KEY_ID", "CW_KEY_SECRET", "GLM_API_KEY")
OPTIONAL_SECRETS = ("PARALLEL_API_KEY",)
SECRETS = (*REQUIRED_SECRETS, *OPTIONAL_SECRETS)
"""Read by the driver via ``rigging.secrets.get_secret``; ``PARALLEL_API_KEY`` is optional."""
THREAD_PINS = ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "CARGO_BUILD_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL")
"""Pinned to ``--cpu`` because Iris CPU is request-only and ``nproc`` exposes the full node."""
DEFAULT_MAX_RETRIES = 3


def _relay_job(value: str) -> str:
    """Validate a non-blank relay job so a quoted unset shell variable fails before submission."""
    if not value.strip():
        raise argparse.ArgumentTypeError(f"must name an Iris relay job, got {value!r}")
    return value


def _base_url(value: str) -> str:
    """Validate a direct OpenAI-compatible http(s) gateway URL ending in ``/v1``."""
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or not parsed.path.endswith("/v1")
    ):
        raise argparse.ArgumentTypeError(f"must be an http(s) URL ending in /v1, got {value!r}")
    return value


def _driver_range(value: str) -> tuple[int, int]:
    """Parse a half-open ``start:end`` driver index range."""
    parts = value.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"must be start:end, got {value!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be integer start:end, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for launching Taskforge driver shards."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("proposals", "output", "policy", "job-prefix"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("drivers", "concurrency", "cpu"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--driver-range", type=_driver_range)
    parser.add_argument("--memory", default="8GB")
    parser.add_argument("--disk", default="50GB")
    parser.add_argument("--target-cluster", default="cw-rno2a")
    parser.add_argument("--ranks")
    parser.add_argument("--resume-held", action="store_true", help="Resume published held workpieces")
    gateway = parser.add_mutually_exclusive_group(required=True)
    gateway.add_argument("--glm-relay-job", type=_relay_job, help="Iris relay job that resolves the GLM gateway")
    gateway.add_argument("--glm-base-url", type=_base_url, help="Direct GLM gateway endpoint ending in /v1")
    return parser


def commands(args: argparse.Namespace, environ: Mapping[str, str]) -> list[list[str]]:
    """Build one ``iris job run`` argv per driver in the requested range; secrets travel by reference only."""
    start, end = args.driver_range or (0, args.drivers)
    if min(args.concurrency, args.cpu) < 1 or not 0 <= start < end <= args.drivers <= BUCKETS:
        raise ValueError(f"Positive concurrency/CPU and nonempty driver range within 1..{BUCKETS} drivers required")
    if missing := [key for key in REQUIRED_SECRETS if not environ.get(key)]:
        raise ValueError(f"Export {', '.join(missing)}")

    # By reference only: Iris delivers them as secret files and records argv in MARIN_PROVENANCE.
    credentials = [item for key in SECRETS if environ.get(key) for item in ("--secret", key, f"env:{key}")]
    pins = [item for key in THREAD_PINS for item in ("-e", key, str(args.cpu))]
    iris_options = {
        "target-cluster": args.target_cluster,
        "cpu": str(args.cpu),
        "memory": args.memory,
        "disk": args.disk,
        "max-retries": str(DEFAULT_MAX_RETRIES),
        "sync-package": "marin-taskforge",
    }
    driver_options = {
        "proposals": args.proposals,
        "output": args.output,
        "policy": args.policy,
        "concurrency": str(args.concurrency),
        "glm-relay-job": args.glm_relay_job,
        "glm-base-url": args.glm_base_url,
        "buckets": str(BUCKETS),
        "ranks": args.ranks or None,
    }
    iris_prefix = [
        *"uv run --frozen iris --cluster=marin job run --no-wait --enable-extra-resources".split(),
        *[item for key, value in iris_options.items() for item in (f"--{key}", value)],
    ]
    driver_prefix = [
        *"python -m taskforge.driver run".split(),
        *[item for key, value in driver_options.items() if value is not None for item in (f"--{key}", value)],
    ]

    built: list[list[str]] = []
    for index in range(start, end):
        bucket_range = f"{BUCKETS * index // args.drivers}:{BUCKETS * (index + 1) // args.drivers}"
        job_name = f"{args.job_prefix}-{index}"
        command = [*iris_prefix, "--job-name", job_name, *credentials, *pins, "--", *driver_prefix]
        command.extend(("--bucket-range", bucket_range))
        if args.resume_held:
            command.append("--resume-held")
        built.append(command)
    return built


def main() -> None:
    """Parse CLI arguments and submit each driver job via ``iris job run``."""
    for command in commands(build_parser().parse_args(), os.environ):
        logger.info("Submitting Iris driver job %s", command[command.index("--job-name") + 1])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
