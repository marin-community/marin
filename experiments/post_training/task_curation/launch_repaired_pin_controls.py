# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the fresh-control jobs for the repaired-pin admission's changed rows.

The 2026-12-01 repaired-pin ruling: every changed-bytes row needs a fresh
oracle/noop control pair at its current bytes before the release enters
admission. The launcher builds each release's manifest from its own per-row
inventory (the ``heredoc_repaired`` rows), stages it to object storage, and
submits the registered shard jobs on the local arm64 cluster under their
registered names. Each shard runs the maintained control stage at the landed
revision, seals its per-row receipts under the release's admission root, and
reports its summary in the job log.
"""

import argparse
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret, resolve_secret_spec

RAW_SCRIPT = "https://raw.githubusercontent.com/marin-community/marin/{revision}/experiments/post_training/task_curation/run_repaired_pin_controls.sh"
CLUSTER = "cw-us-east-08a"
SHARDS = 3
GHCR_AUTH_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/GHCR_READ_PULL_DOCKER_CONFIG/versions/latest"
"""The GHCR pull config the pinned images' registry auth needs, resolved per submission."""


def control_rows(repo: str, revision: str, slug: str) -> list[dict]:
    """The manifest rows for one release: its ``heredoc_repaired`` inventory rows."""
    with open(hf_hub_download(repo, "identity-inventory.jsonl", repo_type="dataset", revision=revision), "rb") as handle:
        lines = handle.read().decode().splitlines()
    rows = []
    for line in lines:
        row = json.loads(line)
        if not row.get("heredoc_repaired"):
            continue
        images = row["images"]
        if images["actor"] != images["grader"]:
            raise ValueError(f"Row {row['id']} serves different actor/grader images; the manifest needs both")
        rows.append(
            {
                "slug": slug,
                "repo": repo,
                "revision": revision,
                "task_id": row["id"],
                "image": images["actor"]["image"],
                "context_sha256": images["actor"]["context_sha256"],
            }
        )
    return rows


def manifest_uri(rows: list[dict], destination: str) -> str:
    StoragePath(destination).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return destination


def shard_script(revision: str, manifest: str, output_root: str, shard: int, shard_count: int) -> str:
    """The in-job script: fetch the landed revision, then run the control stage."""
    tree = f"/workspace/marin-{revision}"
    fetch = (
        f"test -f {tree}/experiments/post_training/task_curation/repaired_pin_controls.py || "
        f"(curl -fsSL --retry 5 --retry-delay 5 -o /workspace/marin-{revision}.tar.gz "
        f"https://github.com/marin-community/marin/archive/{revision}.tar.gz && "
        f"tar -xzf /workspace/marin-{revision}.tar.gz -C /workspace)"
    )
    srcs = f"$(find {tree}/lib -maxdepth 3 -type d -name src | paste -sd: -)"
    return (
        f"{fetch}; "
        f'export PYTHONPATH="{tree}:{srcs}:'
        f'{tree}/vendor/skyrl:{tree}/vendor/skyrl/skyrl-train:{tree}/vendor/harbor/src"; '
        "exec uv tool run --from uv==0.13.5 --python-preference system --python '==3.12.*' --no-python-downloads "
        f"uv run --project {tree}/vendor/skyrl --python-preference system --python '==3.12.*' --no-python-downloads "
        "--frozen --extra cpu --no-group dev --group harbor-test "
        "python -m experiments.post_training.task_curation.repaired_pin_controls "
        f"--manifest {manifest} --output-root {output_root} --shard {shard} --shard-count {shard_count}"
    )


def submit(argv: list[str], log_path: Path, *, secret_sources: Mapping[str, str]) -> None:
    """Run one submission with the resolved secret values in its environment.

    The iris CLI resolves each job spec's ``env:<name>`` reference from this
    environment; the stored spec keeps the reference only.
    """
    env = {**os.environ, **secret_sources}
    env.pop("VIRTUAL_ENV", None)
    with log_path.open("w") as stream:
        result = subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"submission failed: {log_path.read_text()[-2000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="The landed marin revision the shards run at.")
    parser.add_argument("--rst-repo", required=True)
    parser.add_argument("--rst-revision", required=True)
    parser.add_argument("--lego-repo", required=True)
    parser.add_argument("--lego-revision", required=True)
    parser.add_argument("--rst-root", required=True, help="The RST admission root the receipts seal under.")
    parser.add_argument("--lego-root", required=True, help="The Lego-X admission root the receipts seal under.")
    parser.add_argument("--manifest-root", required=True, help="The object-storage root the manifests stage under.")
    parser.add_argument("--job-stamp", required=True, help="The registered job-name stamp, e.g. 20261201a.")
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument(
        "--row-limit",
        type=int,
        default=None,
        help="Limit each release's manifest to its first N rows (the one-row smoke verification).",
    )
    args = parser.parse_args()

    configure_coreweave_s3()
    secret_sources = {
        "DAYTONA_RL_API_KEY": require_secret("DAYTONA_RL_API_KEY"),
        "GHCR_AUTH": resolve_secret_spec(GHCR_AUTH_SPEC).value,
        "HF_TOKEN": require_secret("HF_TOKEN"),
        "CW_KEY_ID": require_secret("CW_KEY_ID"),
        "CW_KEY_SECRET": require_secret("CW_KEY_SECRET"),
    }
    script_uri = RAW_SCRIPT.format(revision=args.revision)
    log_root = Path("build") / "repaired-pin-controls"
    log_root.mkdir(parents=True, exist_ok=True)
    for slug, repo, revision, admission_root in (
        ("rst", args.rst_repo, args.rst_revision, args.rst_root),
        ("lego", args.lego_repo, args.lego_revision, args.lego_root),
    ):
        rows = control_rows(repo, revision, slug)
        if args.row_limit is not None:
            rows = rows[: args.row_limit]
        print(f"{slug}: {len(rows)} control rows")
        manifest = manifest_uri(
            rows, f"{args.manifest_root.rstrip('/')}/repaired-pin-controls-{args.job_stamp}/{slug}-manifest.json"
        )
        output_root = f"{admission_root.rstrip('/')}/controls-{args.job_stamp}"
        for shard in range(args.shards):
            name = f"atlas-{slug}-pin-controls-{args.job_stamp}-s{shard}"
            command = (
                "mkdir -p /workspace && "
                f"curl -fsSL {script_uri} -o /workspace/run_repaired_pin_controls.sh && "
                "bash /workspace/run_repaired_pin_controls.sh "
                f"{args.revision} {manifest} {output_root} {shard} {args.shards}"
            )
            argv = submit_argv(name, command)
            submit(argv, log_root / f"{name}-submission.log", secret_sources=secret_sources)
            print("submitted", name)


SECRET_REFERENCE_NAMES = ("DAYTONA_RL_API_KEY", "GHCR_AUTH", "HF_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET")
"""The secret references the control shards' job spec carries, resolved per submission."""


def submit_argv(name: str, command: str) -> list[str]:
    """The iris submission argv for one control shard.

    The secret references ride BY NAME (``--secret <name> env:<name>``); the
    values resolve from the secret stores into the submission environment at
    submit time, so the stored job spec never carries a plaintext key (the
    campaign launcher's by-name pattern).
    """
    argv = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster",
        CLUSTER,
        "job",
        "run",
        "--no-wait",
        "--enable-extra-resources",
        "--cpu",
        "8",
        "--memory",
        "32GB",
        "--disk",
        "200GB",
        "--gpu",
        "GB200x1",
        "--priority",
        "batch",
        "--timeout",
        "21600",
        "--max-retries",
        "0",
        "--job-name",
        name,
        "--container-profile",
        "container_profile_privileged",
        "--secret-behavior",
        "isolate",
    ]
    for secret in SECRET_REFERENCE_NAMES:
        argv.extend(("--secret", secret, f"env:{secret}"))
    return [*argv, "--", "bash", "-c", command]


if __name__ == "__main__":
    main()
