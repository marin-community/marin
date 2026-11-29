# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the amd64 twin builds for the control children through the Kaniko route.

The 2026-12-02 scheduling ruling: the control children schedule on the x86 CPU
nodes, so every row's pinned arm64 image needs an amd64 twin. The twins build
from the repair lane's staged, digest-keyed context tarballs — the exact
contexts the v4 arm64 images were built from — through the landed Kaniko
build-job pattern (the campaign's image-build route): one executor invocation
per context at ``linux/amd64``, digest-pinned destination tags, and the
context-to-image bindings printed at job end for the caller to join against
the release inventories.

The push credential is the maintained ``GHCR_PUSH_DOCKER_CONFIG`` secret,
delivered under its own name and read in-job from the mounted secret file.
Both the submitter-side validation and the in-job preflight fail closed when
it is absent or not a ghcr.io docker config — nothing builds or pushes
without it.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from rigging.secrets import resolve_secret_spec

BUILDER = (
    "ghcr.io/marin-community/rl-data-openresearcher"
    "@sha256:9e4985160e33e3c448da42d4b2140807267961f426f88720381e2578377f0d60"
)
CONTEXT_BUCKET_REGION = "US-EAST-08A"


SECRET_MOUNT = "/run/rigging/secrets"
PUSH_CONFIG_SECRET = "GHCR_PUSH_DOCKER_CONFIG"
"""The mounted secret carrying the maintained push credential's docker config."""


def build_command(entries: list[dict]) -> str:
    """One kaniko invocation per context; bindings printed at job end.

    The preflight fails closed before any build: the mounted push config must
    exist and carry a ghcr.io auth, and the CW credentials must be mounted.
    """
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
    preflight = (
        "set -eu; "
        f'test -f {SECRET_MOUNT}/{PUSH_CONFIG_SECRET} || {{ echo "FAIL-CLOSED: the mounted '
        f'{PUSH_CONFIG_SECRET} secret is absent at {SECRET_MOUNT}/{PUSH_CONFIG_SECRET}; refusing to build"; exit 3; }}; '
        f'grep -q \'"auths"\' {SECRET_MOUNT}/{PUSH_CONFIG_SECRET} || {{ echo "FAIL-CLOSED: the mounted '
        f'{PUSH_CONFIG_SECRET} secret is not a docker config"; exit 3; }}; '
        f"grep -q 'ghcr.io' {SECRET_MOUNT}/{PUSH_CONFIG_SECRET} || {{ echo \"FAIL-CLOSED: the mounted "
        f'{PUSH_CONFIG_SECRET} secret carries no ghcr.io auth"; exit 3; }}; '
        "mkdir -p /tmp/push-config; "
        f"cp {SECRET_MOUNT}/{PUSH_CONFIG_SECRET} /tmp/push-config/config.json; "
        "export DOCKER_CONFIG=/tmp/push-config; "
        f"test -f {SECRET_MOUNT}/CW_KEY_ID "
        f'|| {{ echo "FAIL-CLOSED: the mounted CW_KEY_ID secret is absent"; exit 3; }}; '
        f"test -f {SECRET_MOUNT}/CW_KEY_SECRET "
        f'|| {{ echo "FAIL-CLOSED: the mounted CW_KEY_SECRET secret is absent"; exit 3; }}; '
        f"export AWS_ACCESS_KEY_ID=$(cat {SECRET_MOUNT}/CW_KEY_ID) "
        f"AWS_SECRET_ACCESS_KEY=$(cat {SECRET_MOUNT}/CW_KEY_SECRET); "
    )
    return preflight + "touch /tmp/bindings.txt; " + " ".join(loop_lines) + " cat /tmp/bindings.txt"


def validate_credential(credential_source: str) -> None:
    """Resolve and validate the push credential submitter-side, never printing it.

    Fails closed before any submission: the source must resolve and the value
    must be a docker config carrying a ghcr.io auth entry.
    """
    try:
        value = resolve_secret_spec(credential_source).value
    except Exception as error:
        raise SystemExit(
            f"FAIL-CLOSED: the push credential source {credential_source!r} does not resolve: "
            f"{type(error).__name__}: {str(error)[:160]}"
        ) from error
    try:
        config = json.loads(value)
    except json.JSONDecodeError as error:
        raise SystemExit(f"FAIL-CLOSED: the push credential at {credential_source!r} is not JSON") from error
    if not isinstance(config.get("auths"), dict) or not any("ghcr.io" in auth for auth in config["auths"]):
        raise SystemExit(f"FAIL-CLOSED: the push credential at {credential_source!r} carries no ghcr.io auth")


def submit_job(job_name: str, entries: list[dict], credential_source: str) -> None:
    validate_credential(credential_source)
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
        # The kaniko builder image has no uv/python: skip Iris's environment
        # setup entirely and run the command as-is (the cohort route's shape).
        "--no-sync",
        "--task-image",
        BUILDER,
        "--cpu",
        "8",
        "--memory",
        "32GB",
        "--disk",
        "200GB",
        "--enable-extra-resources",
        "--timeout",
        "28800",
        "--priority",
        "interactive",
        "--job-name",
        job_name,
        "--secret-behavior",
        "isolate",
        "--secret",
        PUSH_CONFIG_SECRET,
        credential_source,
        "--secret",
        "CW_KEY_ID",
        "env:CW_KEY_ID",
        "--secret",
        "CW_KEY_SECRET",
        "env:CW_KEY_SECRET",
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
        help=(
            f"The maintained push credential's secret source, delivered mounted as {PUSH_CONFIG_SECRET} "
            "(e.g. gcp-secret://projects/hai-gcp-models/secrets/GHCR_PUSH_DOCKER_CONFIG/versions/latest)."
        ),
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
