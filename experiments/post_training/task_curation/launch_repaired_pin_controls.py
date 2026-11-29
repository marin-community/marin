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
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

from huggingface_hub import hf_hub_download
from iris.cli.connect import _resolve_controller_url, client_credentials
from iris.client.client import IrisClient
from iris.cluster.config import load_config
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior, require_secret, resolve_secret_spec
from rigging.timing import Duration

RAW_SCRIPT = "https://raw.githubusercontent.com/marin-community/marin/{revision}/experiments/post_training/task_curation/run_repaired_pin_controls.sh"
CLUSTER = "cw-us-east-08a"
CLUSTER_CONFIG = "/Users/benfeuer/.config/marin/clusters/cw-us-east-08a.yaml"
SHARDS = 3
SECRET_REFERENCE_NAMES = ("DAYTONA_EVAL_API_KEY", "HF_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET")
"""The secret names the control shards' job request carries; the stage mirrors this tuple."""
EVAL_KEY_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/DAYTONA_EVAL_API_KEY/versions/latest"
"""The Daytona eval account's key, resolved on the submitter side per submission."""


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
    tarball = f"/workspace/marin-{revision}.tar.gz"
    fetch = (
        "mkdir -p /workspace && "
        f"test -f {tree}/experiments/post_training/task_curation/repaired_pin_controls.py || "
        f"(curl -fsSL --retry 5 --retry-delay 5 -o {tarball} "
        f"https://github.com/marin-community/marin/archive/{revision}.tar.gz; "
        "echo FETCH-RC=$?; "
        f"ls -la {tarball} 2>/dev/null || echo TARBALL-MISSING; "
        f"head -c 200 {tarball} 2>/dev/null | od -c | head -4; "
        "df -h /workspace | tail -1; "
        f"tar -xzf {tarball} -C /workspace)"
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


def probe_command(revision: str, script_path: str) -> str:
    """The delivery probe through the stage's exact entry path.

    The probe runs in the same environment the control stage runs in — the
    fetched revision, the tree's vendor project, the job's PYTHONPATH — so the
    delivery it proves is the delivery the smoke will see. Its python step runs
    the caller's workdir script, which prints only which secret NAMES reached
    the task, never their values.
    """
    tree = f"/workspace/marin-{revision}"
    tarball = f"/workspace/marin-{revision}.tar.gz"
    fetch = (
        "mkdir -p /workspace && "
        f"test -f {tree}/experiments/post_training/task_curation/repaired_pin_controls.py || "
        f"(curl -fsSL --retry 5 --retry-delay 5 -o {tarball} "
        f"https://github.com/marin-community/marin/archive/{revision}.tar.gz && "
        f"tar -xzf {tarball} -C /workspace)"
    )
    srcs = f"$(find {tree}/lib -maxdepth 3 -type d -name src | paste -sd: -)"
    vendor_paths = f"{tree}/vendor/skyrl:{tree}/vendor/skyrl/skyrl-train:{tree}/vendor/harbor/src"
    return (
        f"{fetch}; "
        f'export PYTHONPATH="{tree}:{srcs}:{vendor_paths}"; '
        f"cd {tree}/vendor/skyrl && "
        "uv tool run --from uv==0.13.5 --python-preference system --python '==3.12.*' --no-python-downloads "
        f"uv run --project {tree}/vendor/skyrl --python-preference system --python '==3.12.*' --no-python-downloads "
        "--frozen --extra cpu --no-group dev --group harbor-test "
        f"python {script_path}"
    )


def probe_workdir_files() -> dict[str, bytes]:
    """The delivery probe's script: which secret NAMES reached the task.

    The probe rides the stage's fetched tree (its PYTHONPATH carries the marin
    sources), so rigging resolves. It prints only NAMES — the rigging bundle's
    presence and the os.environ presence per name — never their values.
    """
    names = json.dumps(SECRET_REFERENCE_NAMES)
    script = (
        "import json, os\n"
        f"names = {names}\n"
        "from rigging.secrets import get_secret\n"
        "bundle = {name: get_secret(name) is not None for name in names}\n"
        "env = {name: (name in os.environ) for name in names}\n"
        "print('PROBE ' + json.dumps({'bundle': bundle, 'env': env}))\n"
    )
    return {"pin-delivery-probe.py": script.encode()}


def build_environment(secret_values: Mapping[str, str]) -> EnvironmentSpec:
    """The job request's environment: the named secrets, isolated bundle, no env vars.

    The values resolve per submission in main(); this builder only carries them
    under their names so the stored job spec redacts rather than records them.
    """
    return EnvironmentSpec(
        env_vars={},
        secrets=dict(secret_values),
        secret_behavior=SecretBehavior.ISOLATE,
        # The jobs run the fetched revision's stage under the image's own
        # runtime: no workspace bundle, no setup sync (the CLI path's --no-sync).
        setup_scripts=[],
        sync_packages=[],
    )


def submit(name: str, command: str, *, secret_values: Mapping[str, str], revision: str, probe: bool = False) -> str:
    """Submit one control shard (or the delivery probe) through the Iris Python API.

    The job request carries the secrets dict BY NAME — the campaign launcher's
    mechanism — and iris delivers the values as the task's read-only secret
    bundle; the stored job spec redacts them. The shellbox factory reads its
    org key from the task environment, so the stage bridges the delivered
    bundle names into os.environ at control time.
    """
    if probe:
        # The probe's script passes as a workdir file so no shell escaping mangles it.
        entrypoint = Entrypoint(
            command=["bash", "-c", probe_command(revision, script_path="$IRIS_WORKDIR/pin-delivery-probe.py")],
            workdir_files=probe_workdir_files(),
        )
        resources_spec = ResourceSpec(cpu=2, memory="8GB", disk="20GB")
        timeout = Duration.from_seconds(600)
    else:
        entrypoint = Entrypoint.from_command("bash", "-c", command)
        # The parent only orchestrates (the child jobs carry the tasks), so it is
        # CPU-only: the 2026-12-02 ruling keeps it out of the training quota's
        # scheduling path entirely.
        resources_spec = ResourceSpec(cpu=8, memory="32GB", disk="200GB")
        timeout = Duration.from_seconds(21600)
    config = load_config(CLUSTER_CONFIG)
    resources = ExitStack()
    controller_url, _ = _resolve_controller_url(config, None, CLUSTER_CONFIG, resources)
    credentials = client_credentials(config, CLUSTER)
    client = IrisClient.remote(controller_url, credentials=credentials)
    job = client.submit(
        entrypoint=entrypoint,
        name=name,
        resources=resources_spec,
        environment=build_environment(secret_values),
        max_task_failures=0,
        max_retries_failure=0,
        timeout=timeout,
        container_profile=job_pb2.ContainerProfile.CONTAINER_PROFILE_PRIVILEGED,
        priority_band=priority_band_value("batch"),
    )
    resources.close()
    print("submitted", str(job.job_id))
    return str(job.job_id)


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
    parser.add_argument(
        "--amd64-twins",
        required=True,
        help="The arm64->amd64 twin mapping document (the control children's x86 images).",
    )
    parser.add_argument("--job-stamp", required=True, help="The registered job-name stamp, e.g. 20261201a.")
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument(
        "--row-limit",
        type=int,
        default=None,
        help="Limit each release's manifest to its first N rows (the one-row smoke verification).",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Submit only the secret-delivery probe job (which NAMES reached the task), then exit.",
    )
    args = parser.parse_args()

    configure_coreweave_s3()
    secret_sources = {
        # Every secret resolves on the SUBMITTER side — the pod has no ADC, so
        # nothing in the task may call the secret managers (the smoke11 finding).
        # GHCR_AUTH dropped: the EVAL org's own GHCR pull secret serves the pinned
        # images (the 2026-12-01 placement ruling).
        "DAYTONA_EVAL_API_KEY": resolve_secret_spec(EVAL_KEY_SPEC).value,
        "HF_TOKEN": require_secret("HF_TOKEN"),
        "CW_KEY_ID": require_secret("CW_KEY_ID"),
        "CW_KEY_SECRET": require_secret("CW_KEY_SECRET"),
    }
    script_uri = RAW_SCRIPT.format(revision=args.revision)
    log_root = Path("build") / "repaired-pin-controls"
    log_root.mkdir(parents=True, exist_ok=True)
    if args.probe:
        name = f"atlas-pin-controls-{args.job_stamp}-probe"
        submit(name, "", secret_values=secret_sources, revision=args.revision, probe=True)
        return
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
                f"{args.revision} {manifest} {output_root} {shard} {args.shards} "
                f"{args.amd64_twins}"
            )
            submit(name, command, secret_values=secret_sources, revision=args.revision)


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
