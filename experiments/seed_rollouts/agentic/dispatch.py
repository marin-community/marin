# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit one runner job per placement slot, detached, and keep a shard ledger beside the lane's status.

A slot is one (teacher, region, endpoint, stream); its runner works through its own share of the
teacher's shard queue at its own speed. Every job is submitted with ``--no-wait`` so that an interrupted
local command cannot cancel it, and every job keeps Daytona's cluster egress and the account's key.

    python experiments/seed_rollouts/agentic/dispatch.py --dry-run
    python experiments/seed_rollouts/agentic/dispatch.py --teacher muse-spark-open-816b-a42b-nvfp4-h100
"""

import argparse
import json
import subprocess
from pathlib import Path

from experiments.seed_rollouts.agentic.placement import Slot, placements

MANIFEST = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic/manifest.parquet"
OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic"
CLUSTER = "marin"
RUNNER = "experiments.seed_rollouts.agentic.runner"
REPO = Path(__file__).resolve().parents[3]
# The Daytona accounts' keys, HF tokenizer token, and Together judge key (me/evals), as OpenBao entries.
SECRET_REFS = (
    "secret/tasks/users/me/daytona",
    "secret/tasks/users/me/rl",
    "secret/tasks/users/me/hf",
    "secret/tasks/users/me/evals",
)
LEAN_SECRET_REFS = ("secret/tasks/users/me/hf",)
WORKER_CPU = 8
WORKER_MEMORY = "32GB"
WORKER_DISK = "100GB"
PRIORITY = {"cw-us-west-01a": "batch", "cw-rno2a": "interactive", "cw-us-east-02a": "interactive"}
# Daytona allows 30 sandbox creations a second (x-ratelimit-limit-sandbox-create) and answers a burst
# with a 400 that Shellbox treats as permanent, so a fleet restart spaces its streams out.
START_GAP_SECONDS = 20


def job_name(slot: Slot, backend: str = "daytona", prefix: str | None = None) -> str:
    """A short stable name for one slot's runner."""
    endpoint = slot.endpoint.rsplit("/", 1)[-1]
    prefix = prefix or ("seed-agentic-lean" if backend == "local" else "seed-agentic")
    return f"{prefix}-{endpoint}-s{slot.stream}"


def submit_arguments(
    teacher: str,
    slot: Slot,
    manifest: str,
    out_root: str,
    start_delay: float = 0.0,
    backend: str = "daytona",
    job_prefix: str | None = None,
    concurrency_override: int | None = None,
) -> list[str]:
    """The detached submission of one slot's runner."""
    if backend == "local":
        profile = [
            "--container-profile",
            "container_profile_userns",
            "--cpu",
            str(WORKER_CPU),
            "--memory",
            "64GB",
            "--disk",
            "80GB",
        ]
        concurrency = 1
        extra_runner = ["--backend", "local"]
        secret_refs = LEAN_SECRET_REFS
    else:
        profile = ["--cpu", str(WORKER_CPU), "--memory", WORKER_MEMORY, "--disk", WORKER_DISK, "--extra", "daytona"]
        concurrency = slot.concurrency
        extra_runner = []
        secret_refs = SECRET_REFS
    return [
        "uv",
        "run",
        "iris",
        "--cluster",
        CLUSTER,
        "job",
        "run",
        "--target-cluster",
        slot.region,
        "--job-name",
        job_name(slot, backend=backend, prefix=job_prefix),
        *profile,
        "--enable-extra-resources",
        "--priority",
        PRIORITY[slot.region],
        "--egress-policy",
        "egress_policy_cluster",
        "--secret-behavior",
        "isolate",
        *[part for ref in secret_refs for part in ("--secret-ref", ref)],
        "--tracking-category",
        "development",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/155",
        "--description",
        f"Seed-task agentic ({backend}) shards for {teacher} on {slot.region} stream {slot.stream}",
        "--no-wait",
        "--",
        "uv",
        "run",
        "--no-sync",
        # RDKit grades a composition-to-SMILES row in process with verifyit's smiles mode, so the
        # runner's own environment carries it.
        "--with",
        "rdkit",
        "python",
        "-m",
        RUNNER,
        "--manifest",
        manifest,
        "--teacher",
        teacher,
        "--region",
        slot.region,
        "--endpoint",
        slot.endpoint,
        "--concurrency",
        str(concurrency if concurrency_override is None else concurrency_override),
        "--stream",
        str(slot.stream),
        "--out-root",
        out_root,
        "--start-delay",
        str(int(start_delay)),
        *extra_runner,
    ]


def running_roots(prefix: str) -> set[str]:
    """The job names Iris reports as running for this lane."""
    result = subprocess.run(
        ["uv", "run", "iris", "--cluster", CLUSTER, "job", "list", "--prefix", f"/benfeuer/{prefix}-teacher"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    running = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith(f"/benfeuer/{prefix}-teacher-") and fields[1] == "running":
            running.add(fields[0].rsplit("/", 1)[-1])
    return running


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", action="append", help="Only these teachers; default every one.")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="TEACHER:STREAM",
        help="Do not submit this stream; used while a smoke run owns it.",
    )
    parser.add_argument("--manifest", default=MANIFEST, help="Dispatchable manifest parquet.")
    parser.add_argument("--out-root", default=OUT_ROOT, help="Root for rollouts, archives and the ledger.")
    parser.add_argument("--backend", choices=("daytona", "local"), default="daytona", help="Sandbox backend.")
    parser.add_argument("--job-prefix", help="Iris root prefix for this production queue revision.")
    parser.add_argument("--concurrency", type=int, help="Override the number of sandboxes per teacher slot.")
    parser.add_argument("--dry-run", action="store_true", help="Print the submissions without running them.")
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Submit only streams whose root job is not running, so a lost stream is healed without touching the rest.",
    )
    arguments = parser.parse_args()
    prefix = arguments.job_prefix or ("seed-agentic-lean" if arguments.backend == "local" else "seed-agentic")
    if arguments.concurrency is not None and arguments.concurrency < 1:
        parser.error("--concurrency must be positive")
    running = running_roots(prefix) if arguments.only_missing else None
    submitted = []
    launched = 0
    for teacher, placement in placements().items():
        if arguments.teacher and teacher not in arguments.teacher:
            continue
        for slot in placement.slots:
            if f"{teacher}:{slot.stream}" in arguments.skip:
                continue
            if running is not None and job_name(slot, backend=arguments.backend, prefix=prefix) in running:
                continue
            command = submit_arguments(
                teacher,
                slot,
                arguments.manifest,
                arguments.out_root,
                start_delay=launched * START_GAP_SECONDS,
                backend=arguments.backend,
                job_prefix=prefix,
                concurrency_override=arguments.concurrency,
            )
            launched += 1
            if arguments.dry_run:
                submitted.append({"teacher": teacher, "slot": slot.stream, "command": " ".join(command)})
                continue
            result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=False)
            root = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
            submitted.append(
                {
                    "teacher": teacher,
                    "slot": slot.stream,
                    "endpoint": slot.endpoint,
                    "root": root,
                    "exit": result.returncode,
                }
            )
            print(json.dumps(submitted[-1], sort_keys=True), flush=True)
    if arguments.dry_run:
        print(json.dumps(submitted, indent=1))


if __name__ == "__main__":
    main()
