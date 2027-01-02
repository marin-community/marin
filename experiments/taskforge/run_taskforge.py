# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit sized Iris drivers over stable SHA256 input-key buckets.

--drivers N partitions 4096 buckets; --driver-range a:b launches only that half-open
range of drivers. To resize the last quarter of 32 drivers to 16, cancel 24:32 and
launch --drivers 64 --driver-range 48:64 under a new job prefix.
"""

import argparse
import os
import subprocess

from rigging.secrets import get_secret

# Iris tracking category of the drivers: they produce synthetic task data.
TRACKING_CATEGORY = "data-processing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "output", "policy", "job-prefix"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--arm", choices=("S", "T"), required=True)
    for name in ("drivers", "concurrency", "cpu"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--driver-range", type=lambda value: tuple(map(int, value.split(":"))))
    parser.add_argument("--memory", default="8GB")
    parser.add_argument("--disk", default="50GB")
    parser.add_argument("--target-cluster", default="cw-rno2a")
    parser.add_argument("--ranks")
    parser.add_argument("--resume-held", action="store_true", help="Resume published held workpieces")
    parser.add_argument(
        "--secret-ref",
        dest="secret_refs",
        action="append",
        default=[],
        help="OpenBao secret ref to deliver with --secret-behavior isolate (repeatable).",
    )
    parser.add_argument(
        "--tracking-gh-issue",
        help="GitHub issue the drivers are for, as its URL or <owner>/<repo>#<n>. Copied to Finelog.",
    )
    args = parser.parse_args()
    start, end = args.driver_range or (0, args.drivers)
    if min(args.concurrency, args.cpu) < 1 or not 0 <= start < end <= args.drivers <= 4096:
        raise ValueError("Positive concurrency/CPU and nonempty driver range within 1..4096 drivers required")
    endpoint = tuple(key for key in ("GLM_RELAY_JOB", "GLM_BASE_URL") if os.environ.get(key))
    if len(endpoint) != 1:
        raise ValueError("Set exactly one of GLM_RELAY_JOB and GLM_BASE_URL")
    if args.secret_refs:
        credentials = ["--secret-behavior", "isolate"]
        for ref in args.secret_refs:
            credentials.extend(["--secret-ref", ref])
    else:
        if not get_secret("GLM_API_KEY"):
            raise ValueError(
                "Missing GLM_API_KEY. Pass --secret-ref secret/tasks/users/me/<entry> (preferred), "
                "or set GLM_API_KEY locally with IRIS_ENABLE_INSECURE_SECRET=1."
            )
        credentials = ["--secret", "GLM_API_KEY", "secret:GLM_API_KEY"]
        if get_secret("PARALLEL_API_KEY"):
            credentials.extend(["--secret", "PARALLEL_API_KEY", "secret:PARALLEL_API_KEY"])
    credentials += ["-e", endpoint[0], os.environ[endpoint[0]]]
    options = {
        "target-cluster": args.target_cluster,
        "cpu": str(args.cpu),
        "memory": args.memory,
        "disk": args.disk,
        "max-retries": "3",
        "sync-package": "marin-taskforge",
        "tracking-category": TRACKING_CATEGORY,
    }
    if args.tracking_gh_issue:
        options["tracking-gh-issue"] = args.tracking_gh_issue
    driver = {name: str(getattr(args, name)) for name in ("inputs", "output", "policy", "arm", "concurrency")}
    driver["buckets"] = "4096"
    if args.ranks:
        driver["ranks"] = args.ranks
    pins = [
        item
        for key in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "CARGO_BUILD_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL")
        for item in ("-e", key, str(args.cpu))
    ]
    for index in range(start, end):
        options["job-name"] = f"{args.job_prefix}-{index}"
        driver["bucket-range"] = f"{4096 * index // args.drivers}:{4096 * (index + 1) // args.drivers}"
        command = "uv run --frozen iris --cluster=marin job run --no-wait --enable-extra-resources".split()
        command += [item for key, value in options.items() for item in (f"--{key}", value)]
        command += [*credentials, *pins, "--", "python", "-m", "taskforge.driver", "run"]
        command += [item for key, value in driver.items() for item in (f"--{key}", value)]
        if args.resume_held:
            command.append("--resume-held")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
