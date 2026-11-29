# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the amd64 twin builds for the control children through the Kaniko route.

The 2026-12-02 scheduling ruling: the control children schedule on the x86 CPU
nodes, so every row's pinned arm64 image needs an amd64 twin. The twins build
from the repair lane's staged, digest-keyed context tarballs — the exact
contexts the v4 arm64 images were built from — through the landed Kaniko
build-job pattern (the campaign's image-build route): one executor invocation
per context at ``linux/amd64``, digest-pinned destination tags, the push
credential only via the named ``config.json`` secret delivery, and the
context-to-image bindings printed at job end for the caller to join against
the release inventories.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

BUILDER = (
    "ghcr.io/marin-community/rl-data-openresearcher"
    "@sha256:9e4985160e33e3c448da42d4b2140807267961f426f88720381e2578377f0d60"
)
CONTEXT_BUCKET_REGION = "US-EAST-08A"


def build_command(entries: list[dict]) -> str:
    """One kaniko invocation per context; bindings printed at job end."""
    loop_lines = []
    for entry in entries:
        digest = entry["context"]
        short = digest[:16]
        tag = entry["tag"]
        loop_lines.append(
            f"/kaniko/executor --context={entry['context_uri']} --dockerfile=Dockerfile "
            f"--destination={tag} --custom-platform=linux/amd64 --single-snapshot --cache=false "
            "--compressed-caching=false --reproducible "
            f"--image-name-with-digest-file=/tmp/{short}.digest; "
            f'echo "{digest} {entry["package"]}@$(cat /tmp/{short}.digest)" >> /tmp/bindings.txt; '
            f'echo "BUILT {digest} {entry["package"]}@$(cat /tmp/{short}.digest)"'
        )
    exports = (
        "export AWS_ACCESS_KEY_ID=$(cat /run/rigging/secrets/CW_KEY_ID) "
        "AWS_SECRET_ACCESS_KEY=$(cat /run/rigging/secrets/CW_KEY_SECRET); "
    )
    return "set -eu; " + exports + "touch /tmp/bindings.txt; " + " ".join(loop_lines) + " cat /tmp/bindings.txt"


def submit_job(job_name: str, entries: list[dict], credential_source: str) -> None:
    command = build_command(entries)
    environment = {**os.environ}
    args_list = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=cw-us-east-08a",
        "job",
        "run",
        "--no-wait",
        "--task-image",
        BUILDER,
        "--cpu",
        "8",
        "--memory",
        "32GB",
        "--disk",
        "200GB",
        "--timeout",
        "28800",
        "--priority",
        "interactive",
        "--job-name",
        job_name,
        "--secret-behavior",
        "isolate",
        "--secret",
        "config.json",
        credential_source,
        "--secret",
        "CW_KEY_ID",
        "env:CW_KEY_ID",
        "--secret",
        "CW_KEY_SECRET",
        "env:CW_KEY_SECRET",
        "-e",
        "DOCKER_CONFIG",
        "/run/rigging/secrets",
        "-e",
        "S3_ENDPOINT",
        "https://cwobject.com",
        "-e",
        "S3_FORCE_PATH_STYLE",
        "false",
        "-e",
        "AWS_REGION",
        CONTEXT_BUCKET_REGION,
        "-e",
        "AWS_EC2_METADATA_DISABLED",
        "true",
        "--",
        "/busybox/sh",
        "-c",
        command,
    ]
    log_root = Path("build") / "twin-builds"
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / f"{job_name}-submit.log").open("w") as output:
        completed = subprocess.run(args_list, env=environment, stdout=output, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise SystemExit(f"{job_name}: submission failed (see build/twin-builds/{job_name}-submit.log)")
    print(f"submitted /benfeuer/{job_name}: {len(entries)} contexts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="The build plan JSON: [{context, context_uri, package, tag}].")
    parser.add_argument("--shard-count", type=int, default=4)
    parser.add_argument("--job-stamp", required=True, help="The job-name stamp, e.g. 20261202a.")
    parser.add_argument(
        "--credential-source",
        required=True,
        help="The maintained push credential's secret source for config.json (e.g. env:GHCR_PUSH_DOCKER_CONFIG).",
    )
    parser.add_argument(
        "--repaired-digests",
        required=True,
        help="The repair lane's all-repaired-digests.json ledger; every plan context must appear under its slug.",
    )
    args = parser.parse_args()

    ledger = json.loads(Path(args.repaired_digests).read_text())
    unlisted = [
        (entry["slug"], entry["context"][:12])
        for entry in json.loads(Path(args.plan).read_text())
        if entry["context"] not in ledger.get(entry["slug"], [])
    ]
    if unlisted:
        raise SystemExit(
            f"{len(unlisted)} plan context(s) are not in the repaired-digests ledger (failing closed): {unlisted}"
        )

    entries = json.loads(Path(args.plan).read_text())
    # Contiguous chunks keep the plan's head (the smoke rows' contexts) in job 0,
    # so the smoke mapping assembles from one job's bindings.
    size = -(-len(entries) // args.shard_count)
    chunks = [entries[i * size : (i + 1) * size] for i in range(args.shard_count)]
    for shard, chunk in enumerate(chunks):
        if not chunk:
            continue
        job_name = f"atlas-pin-twin-amd64-{shard}-{args.job_stamp}"
        submit_job(job_name, chunk, args.credential_source)


if __name__ == "__main__":
    main()
