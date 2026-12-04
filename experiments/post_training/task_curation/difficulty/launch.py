# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared regional CPU-job envelope for the importer and controller."""

import sys

from rigging.timing import Duration
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL

JOB_TIMEOUT = Duration.from_hours(72)
DAYTONA_API_URL = DEFAULT_DAYTONA_API_URL
DAYTONA_TARGET = "us"
GRADING_ADMISSION_COMMAND = (
    sys.executable,
    "-m",
    "shellbox.backends.daytona.usage_cli",
    "--api-key-env",
    "DAYTONA_DATA_API_KEY",
    "--limits",
    "data",
    "--target",
    DAYTONA_TARGET,
    # The DATA organization carries 2000 vCPU (2026-12-04 coordinator ruling:
    # difficulty grading runs there because it permits the declarative builds
    # the waves use; the RL organization rejects them and keeps its snapshot
    # budget for the training relaunch). A two-thirds headroom reserve leaves
    # one-third of the quota — ~667 vCPU — for difficulty grader sandboxes; the
    # eval organization is overflow only and never routed.
    "--headroom",
    "0.6666666666666667",
)


def cpu_job_command(name: str) -> list[str]:
    return [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--job-name",
        name,
        "--target-cluster=cw-rno2a",
        "--cpu",
        "4",
        "--memory",
        "8GB",
        "--disk",
        "10GB",
        "--enable-extra-resources",
        "--priority",
        "interactive",
        "--timeout",
        str(int(JOB_TIMEOUT.to_seconds())),
        "--max-retries",
        "0",
        "--no-wait",
    ]
