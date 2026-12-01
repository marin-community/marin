# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the regional Kaniko build for the accepted cohorts' images.

Follows the landed launch-kaniko pattern (sealed regional builder, digest-pinned
destination, credentials only via the secret-delivered Docker config): one GHCR
package for the cohort conversion images, one tag per cohort; the job records
each cohort's digest into a bindings manifest staged beside the contexts for the
conversion's image-bindings input. Interactive priority per the operator
directive.
"""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BUILDER = (
    "ghcr.io/marin-community/rl-data-openresearcher"
    "@sha256:9e4985160e33e3c448da42d4b2140807267961f426f88720381e2578377f0d60"
)
PACKAGE = "ghcr.io/marin-community/rl-data-cohort-taskspec"


def ghcr_auth_header() -> str:
    """The Basic-auth header value for the local Docker credential helper."""
    config = json.loads((Path.home() / ".docker" / "config.json").read_text())
    helper = config.get("credHelpers", {}).get("ghcr.io") or config["credsStore"]
    credential = json.loads(subprocess.check_output([f"docker-credential-{helper}", "get"], input=b"ghcr.io\n"))
    return base64.b64encode((credential["Username"] + ":" + credential["Secret"]).encode()).decode()


def _log_free_lines(stdout: str) -> list[str]:
    """The output lines that are not iris log noise or the OAuth scope warning."""
    return [
        line.strip()
        for line in stdout.splitlines()
        if line.strip() and not line.startswith("I2026") and not line.startswith("Not all requested scopes")
    ]


def wait_terminal_state(stdout: str) -> str:
    """The job state `iris job wait` prints: its final non-log line."""
    lines = _log_free_lines(stdout)
    return lines[-1] if lines else ""


def describe_state(stdout: str) -> str | None:
    """The job state `iris job describe` records, or None when it printed no state."""
    for line in _log_free_lines(stdout):
        if line.startswith("State:"):
            return line.split()[1]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contexts-manifest", required=True, help="The staged cohort-to-context manifest (from cohort_build_contexts)."
    )
    parser.add_argument("--context-root", required=True, help="The regional bucket root the contexts were staged under.")
    parser.add_argument(
        "--bindings-uri", required=True, help="Where the job writes the source-to-pinned-image bindings manifest."
    )
    parser.add_argument("--tag-prefix", default="cohort")
    parser.add_argument("--job-name", default="atlas-taskspec-cohort-image-build")
    args = parser.parse_args()
    job_name = args.job_name

    contexts = json.loads(Path(args.contexts_manifest).read_text())
    staged_manifest = args.context_root.rstrip("/") + "/contexts-manifest.json"
    subprocess.run(
        ["uv", "run", "--no-sync", "fsutil", "cp", args.contexts_manifest, staged_manifest],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    # The build plan is inline: kaniko reads the s3:// context archives directly
    # (the executor image has no curl/tar and needs none), so the command carries
    # one executor invocation per cohort with its s3 context and destination.
    def cohort_tag(entry) -> str:
        slug = entry["source_id"].partition(":")[2].replace("/", "-").replace("@", "-").lower()
        return f"{args.tag_prefix}-{slug[:48].rstrip('-')}"

    def cohort_reference(entry) -> str:
        return f"{PACKAGE}:{cohort_tag(entry)}"

    loop_lines = []
    for entry in contexts:
        destination = cohort_reference(entry)
        digest_binding = f"{entry['source_id']} {destination}@$(cat /tmp/digest.txt)"
        loop_lines.append(
            f"/kaniko/executor --context={entry['context_uri']} --dockerfile={entry['dockerfile']} "
            f"--destination={destination} "
            "--custom-platform=linux/amd64 --single-snapshot --cache=false --compressed-caching=false "
            "--reproducible --image-name-with-digest-file=/tmp/digest.txt; "
            f'echo "{digest_binding}" >> /tmp/bindings.txt; '
        )
    command = (
        "set -eu; "
        # kaniko's snapshot denylist auto-detects mounted paths from
        # /proc/self/mountinfo, and every Iris task mounts its workdir volume at
        # /app — so writes under /app (the cohort Dockerfiles' WORKDIR and its
        # COPY targets) silently vanish from the built image. The build runs
        # privileged and unmounts /app first; the builder image carries no /app,
        # so nothing else is exposed. Fail closed if the mount survives.
        "cd /; umount /app; "
        "grep -qs ' /app ' /proc/self/mountinfo && "
        "{ echo '/app is still mounted; the snapshot denylist would drop it' >&2; exit 1; } || true; "
        + " ".join(loop_lines)
        + " cat /tmp/bindings.txt"
    )

    environment = {
        **os.environ,
        "ATLAS_GHCR_DOCKER_CONFIG": json.dumps({"auths": {"ghcr.io": {"auth": ghcr_auth_header()}}}),
    }
    job_name = args.job_name

    # The command is idempotent on its own output: a job that already ran and
    # succeeded needs no resubmission — a resume completes its bindings. A job
    # at any other state refuses (a failed build is a real signal; a retry
    # takes a fresh job name).
    describe = subprocess.run(
        ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "describe", f"/benfeuer/{job_name}"],
        env=environment,
        capture_output=True,
        text=True,
    )
    existing = describe_state(describe.stdout)
    if existing == "succeeded":
        print(f"build job already succeeded: /benfeuer/{job_name}")
    elif existing is not None:
        raise SystemExit(f"the build job {job_name} sits at {existing}; a retry takes a fresh job name")
    else:
        _submit(args, contexts, job_name, command, environment)

    wait = ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "wait", f"/benfeuer/{job_name}"]
    wait_state = subprocess.run(wait, env=environment, capture_output=True, text=True)
    if wait_state.returncode or wait_terminal_state(wait_state.stdout) != "succeeded":
        print(wait_state.stdout[-2000:], file=sys.stderr)
        raise SystemExit(f"the build job {job_name} did not succeed")
    print(f"build job succeeded: /benfeuer/{job_name}")

    lines = [f"{entry['source_id']} {registry_binding(cohort_reference(entry))}" for entry in contexts]
    bindings_path = Path("build") / f"{job_name}-bindings.txt"
    bindings_path.write_text("\n".join(lines) + "\n")
    upload = ["uv", "run", "--no-sync", "fsutil", "cp", str(bindings_path), args.bindings_uri]
    subprocess.run(upload, check=True, stdout=subprocess.DEVNULL)
    print(f"bindings written: {args.bindings_uri}")


def _submit(args: argparse.Namespace, contexts: list[dict], job_name: str, command: str, environment: dict) -> None:
    """Submit the regional build job; the wait loop resumes it from the registry."""
    args_list = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--no-wait",
        "--target-cluster=cw-us-east-02a",
        "--no-sync",
        "--task-image",
        BUILDER,
        "--cpu",
        "8",
        "--memory",
        "128GB",
        "--disk",
        "300GB",
        "--enable-extra-resources",
        "--timeout",
        "259200",
        "--priority",
        "interactive",
        "--container-profile",
        "container_profile_privileged",
        "--job-name",
        job_name,
        "--secret-behavior",
        "isolate",
        "--secret",
        "config.json",
        "env:ATLAS_GHCR_DOCKER_CONFIG",
        "--secret",
        "CW_KEY_ID",
        "env:CW_KEY_ID",
        "--secret",
        "CW_KEY_SECRET",
        "env:CW_KEY_SECRET",
        "--secret",
        "HF_TOKEN",
        "env:HF_TOKEN",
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
        "US-EAST-02A",
        "-e",
        "AWS_EC2_METADATA_DISABLED",
        "true",
        "--",
        "/busybox/sh",
        "-c",
        command,
    ]
    (Path("build") / "kaniko-submit.log").parent.mkdir(exist_ok=True)
    with (Path("build") / "kaniko-submit.log").open("w") as output:
        completed = subprocess.run(args_list, env=environment, stdout=output, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    print(f"cohort image build job submitted: /benfeuer/{job_name}")


def registry_binding(destination: str) -> str:
    """The bindings line for one built destination: its registry-resolved digest pin.

    The job's own stdout (``cat /tmp/bindings.txt``) is not captured anywhere a
    submitter can read, so the authoritative source is the registry: the tag the
    job pushed resolves to its manifest digest, which is the pin a rewrite binds.
    """
    repository = destination.partition(":")[0]
    tag = destination.partition(":")[2]
    token_request = urllib.request.Request(
        f"https://ghcr.io/token?scope=repository:{repository.partition('ghcr.io/')[2]}:pull",
        headers={"Authorization": f"Basic {ghcr_auth_header()}"},
    )
    token = json.loads(urllib.request.urlopen(token_request).read())["token"]
    request = urllib.request.Request(
        f"https://ghcr.io/v2/{repository.partition('ghcr.io/')[2]}/manifests/{tag}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json",
        },
    )
    raw = urllib.request.urlopen(request).read()
    digest = hashlib.sha256(raw).hexdigest()
    return f"{destination}@{repository}@sha256:{digest}"


if __name__ == "__main__":
    main()
