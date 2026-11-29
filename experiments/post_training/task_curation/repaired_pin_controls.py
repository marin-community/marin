# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh oracle/noop controls at changed rows' current bytes.

The 2026-12-01 repaired-pin ruling: a row whose task bytes differ from the
canonical oracle receipt has no oracle outcome at its current bytes, and
graders fail closed. This stage runs each changed row's oracle tier (the task's
own solution commands through the harness; reward must equal 1.0) and noop tier
(the empty scripted run; reward must equal 0.0) on the row's digest-pinned
image through the local arm64 task machine, and seals one control receipt per
row. A failing row is evidence, not an infra retry: its receipt records the
failing outcome and the release's admission accounting excludes the row under
the ``control_failed`` key. Rows the Daytona backend serves are routed there by
the task's own ``required_backend`` declaration; the local arm64 machine serves
the digest-pinned rows.

The execution semantics mirror the repair lane's validated proof machinery
(the RolloutEngine with the scripted-command model shim), promoted into a
maintained batch stage: the manifest names the rows, the shards partition them,
and every row seals its receipt even when it fails.
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import platform
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
from marinskyrl.task_machine_factories import task_machine_factories
from omegaconf import OmegaConf
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import ModelTurn, TaskRolloutSpec
from shellbox.machine import MachineFactory
from skyrl_gym.rollout_specs import ShellHarnessSettings, shell_harness
from taskcompendium.identity import canonical_sha256, task_spec_sha256
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.pin_task_lowering import bind_runtime

LOGGER = logging.getLogger(__name__)

DISK_ROOT = os.environ.get("REPAIRED_PIN_DISK_ROOT", "/var/lib/shellbox-disk-pool")
"""The local backend's disk pool root; overridable for a host rehearsal (the job keeps the pod default)."""
LOCAL = {
    "backend": "local",
    "cpus": 1,
    "memory_mb": 2048,
    "storage_mb": None,
    "gpus": 0,
    "network": "allow",
    "user": None,
    "startup_timeout": 600,
    "cleanup_timeout": 60,
}
ORACLE_REWARD = 1.0
NOOP_REWARD = 0.0


def row_manifest(rows_path: str) -> list[dict]:
    """The control manifest: one entry per changed row, exact pins included."""
    rows = (
        json.loads(StoragePath(rows_path).read_text())
        if rows_path.startswith("s3://")
        else json.loads(Path(rows_path).read_text())
    )
    required = {"slug", "repo", "revision", "task_id", "image", "context_sha256"}
    for row in rows:
        missing = required - set(row)
        if missing:
            raise ValueError(f"Control manifest row lacks {sorted(missing)}: {row.get('task_id')}")
    ids = [row["task_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Control manifest duplicates a task")
    return rows


def load_row_task(repo: str, revision: str, task_id: str) -> dict:
    """The published row (its task_spec and runtime) for one task id."""
    local = hf_hub_download(
        repo, "tasks.parquet", revision=revision, repo_type="dataset", token=require_secret("HF_TOKEN")
    )
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            task = json.loads(row["task_spec"])
            if task["id"] == task_id:
                return row
    raise ValueError(f"Release {repo}@{revision} carries no row for task {task_id}")


CONTAINER_SESSION_YAML = Path("/app/vendor/skyrl/skyrl-train/skyrl_train/config/task_session_config/default.yaml")


def rollout_spec_settings(yaml_path: Path | None = None) -> dict:
    """The task_spec session settings, from the fetched tree's vendor when it carries them.

    The stage runs at the fetched revision with that tree's own vendor
    environment; the container's baked tree is only the fallback for a checkout
    that does not vendor SkyRL.
    """
    tree_yaml = (
        Path(__file__).resolve().parents[3]
        / "vendor/skyrl/skyrl-train/skyrl_train/config/task_session_config/default.yaml"
    )
    path = yaml_path or (tree_yaml if tree_yaml.exists() else CONTAINER_SESSION_YAML)
    return yaml.safe_load(path.read_text())["task_spec"]


def rollout_spec(row: dict) -> TaskRolloutSpec:
    """The task rollout spec with the local arm64 task and verifier machines."""
    assert platform.machine() in {
        "aarch64",
        "arm64",
    }, platform.machine()  # the job's Linux arm64 and the macOS rehearsal
    settings = rollout_spec_settings()
    settings["session"]["max_turns"] = 8
    dataset = json.loads(row["task_spec"])["source"]["dataset"]
    settings["task_machine_by_dataset"] = {dataset: dict(LOCAL)}
    settings["verifier_machine_by_dataset"] = {dataset: dict(LOCAL)}
    return TaskRolloutSpec.model_validate_json(bind_runtime(row, settings)["task_rollout_spec"])


def oracle_commands(task: dict) -> list[str]:
    """The oracle tier's scripted commands: stage and run the task's own solution."""
    solution = next(resource for resource in task["resources"]["oracle"] if resource["path"] == "solution/solve.sh")
    solve = base64.b64decode(solution["source"]["content_base64"]).decode()
    return [
        "pwd; id -u; ls -la / /app 2>&1 | head -30",
        f"cat > /tmp/solve.sh <<'SOLVEEOF'\n{solve}\nSOLVEEOF\nbash /tmp/solve.sh; echo exit=$?",
    ]


def scripted_model(commands: list[str], harness: str):
    """The proof machinery's model shim: the harness executes exactly these commands."""
    seen: list[list] = []
    shell_tool = ShellHarnessSettings.model_validate_json(harness.split(":", 1)[1]).shell_tool

    def complete(request):
        index = len(seen)
        seen.append(request)
        tool, key = {"name": shell_tool.name}, shell_tool.command_parameter
        turns = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": tool["name"], "arguments": json.dumps({key: command})},
                    }
                ],
            }
            for i, command in enumerate(commands)
        ] + [{"role": "assistant", "content": "Done."}]
        prompt = (*request.continuation.served_token_ids, 90, 91) if request.continuation is not None else (10, 11)
        message = turns[index]
        return ModelTurn(message, prompt, (20 + index,), (-0.5,), "tool_calls" if message.get("tool_calls") else "stop")

    return complete


def declares_storage(entry: dict) -> bool:
    """Whether the row's published runtime machine template declares storage."""
    row = load_row_task(entry["repo"], entry["revision"], entry["task_id"])
    runtime = json.loads(row["runtime"]) if isinstance(row.get("runtime"), str) else row.get("runtime", {})
    return (runtime.get("task_machine") or {}).get("storage_mb") is not None


DELIVERED_SECRET_NAMES = (
    "DAYTONA_EVAL_API_KEY",
    "GHCR_AUTH",
    "HF_TOKEN",
    "CW_KEY_ID",
    "CW_KEY_SECRET",
)
"""The secret names the job request carries; the launcher's SECRET_REFERENCE_NAMES mirrors it."""


def bridge_delivered_secrets() -> None:
    """Move the delivered secret bundle's names into the task environment.

    iris delivers the job request's secrets as the task's read-only bundle
    (``rigging.secrets`` resolves them); the shellbox factory config reads its
    org key from the environment, so the control stage bridges the delivered
    names in before building the factories.
    """
    from rigging.secrets import get_secret  # noqa: PLC0415

    for name in DELIVERED_SECRET_NAMES:
        value = get_secret(name)
        if value and name not in os.environ:
            os.environ[name] = value


async def build_factories(rows: list[dict]) -> dict[str, MachineFactory]:
    """The control factories, with the verified LOCAL disk pool when any row declares storage.

    The LOCAL backend enforces a machine's declared ``storage_mb`` only through a
    verified disk pool; the rows' published runtimes declare it (the Lego cohort:
    5120 MB), so a plain factory refuses the row at machine validation (the
    2026-12-01 smoke6 finding). The pool verifies the privileged worker's disk
    root — the node-side placement the job's profile provides.
    """
    bridge_delivered_secrets()
    factories = task_machine_factories(
        OmegaConf.create({"local": {"disk_root": DISK_ROOT, "registry_auth_secret": "GHCR_AUTH"}})
    )
    # The graders' delivery path selects the Daytona backend; the controls run it
    # on the EVAL account with declarative builds (the acceptance-controls path,
    # 3bea588213): no named snapshots, so the RL quota and the cross-lane lock
    # disappear. The factory is inlined rather than imported because that module
    # pulls the marin execution stack, whose jax dependency the vendor
    # environment does not carry (the 2026-12-01 smoke10 finding).
    from rigging.secrets import get_secret  # noqa: PLC0415

    # The eval key resolves on the SUBMITTER side and arrives in the delivered
    # bundle; the pod has no ADC, so nothing here may call the secret managers
    # (the smoke11 finding: the in-task GSM fallback died at DefaultCredentialsError).
    eval_key = get_secret("DAYTONA_EVAL_API_KEY")
    if not eval_key:
        raise RuntimeError(
            "the delivered bundle lacks DAYTONA_EVAL_API_KEY; the launcher must resolve it per submission"
        )
    from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory  # noqa: PLC0415

    connection = DaytonaConnection(
        api_key=eval_key,
        api_url=os.environ.get("DAYTONA_API_URL", DEFAULT_DAYTONA_API_URL),
        target=os.environ.get("DAYTONA_TARGET", "us"),
    )
    factories["daytona"] = DaytonaMachineFactory(
        client_factory=connection.client_factory(), image_build=DaytonaImageBuild.DECLARATIVE
    )
    prepare_disk_root(DISK_ROOT)
    if any(declares_storage(entry) for entry in rows):
        from rigging.secrets import get_secret  # noqa: PLC0415
        from shellbox.backends.local.disk import verified_local_disk_pool  # noqa: PLC0415
        from shellbox.backends.local.machine import LocalMachineFactory  # noqa: PLC0415
        from shellbox.machine import Backend  # noqa: PLC0415

        # The pinned images pull through skopeo with the GHCR pull config as the
        # authfile (the difficulty runtime's pattern); without it the preparation
        # dies at the registry auth (the 2026-12-01 smoke8 finding).
        authfile = Path(DISK_ROOT) / "registry-auth.json"
        authfile.write_text(get_secret("GHCR_AUTH"))
        authfile.chmod(0o600)
        pool = await verified_local_disk_pool(Path(DISK_ROOT))
        factories[Backend.LOCAL] = LocalMachineFactory(authfile=authfile, disk_pool=pool)
    return factories


async def run_control(factories, spec_obj: TaskRolloutSpec, task: dict) -> dict:
    """Run one row's oracle and noop tiers; return the sealed outcome record."""
    engine = RolloutEngine(factories, {spec_obj.harness: shell_harness(spec_obj.harness)})
    outcomes = {}
    for name, commands in (("oracle", oracle_commands(task)), ("noop", [])):
        result = await engine.run_task(spec_obj, scripted_model(commands, spec_obj.harness))
        outcomes[name] = {
            "status": result.grade.status.value,
            "reward": result.grade.reward,
            "error": (result.grade.error or "")[:500],
        }
        LOGGER.info("%s: %s reward=%s status=%s", task["id"], name, result.grade.reward, result.grade.status.value)
    return outcomes


def prepare_disk_root(root: str) -> None:
    """Ensure the local backend's disk pool root exists, tolerating helper drift.

    The proof machinery's container helper prepared the scratch disk under this
    root, but the container's vendored runtime_environment renamed its entrypoint
    across images (local_disk_setup_script vs task_setup_script), which failed
    every 2026-12-01 control shard at import time before any row ran. The
    shellbox local backend creates and verifies its own pool under the root at
    machine creation, so a missing or renamed helper reduces to ensuring the
    root directory exists.
    """
    directory = Path(root)
    try:
        import cloud.iris.runtime_environment as runtime_environment  # noqa: PLC0415  # the container's optional runtime helper
    except ImportError:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)
        return
    setup = getattr(runtime_environment, "local_disk_setup_script", None)
    if setup is None:
        # The verified pool requires the root root-owned and mode 0700; mkdir's
        # mode applies only to new leaves, so chmod the pre-existing directory too.
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)
        return
    subprocess.run(["bash", "-c", setup(root)], check=True)


async def control_row(entry: dict, output_root: Path, factories: dict) -> dict:
    """Run one row's fresh control pair and seal its receipt."""
    row = load_row_task(entry["repo"], entry["revision"], entry["task_id"])
    task = json.loads(row["task_spec"])
    for env in (task["environment_requirements"], task["grader"]["environment"]):
        if env.get("docker_image") != entry["image"]:
            raise ValueError(f"Row {task['id']} serves another image than its manifest entry")
    spec_obj = rollout_spec(row)
    outcomes = await run_control(factories, spec_obj, task)
    runtime = row.get("runtime")
    receipt = {
        "task_id": task["id"],
        "task_sha256": task_spec_sha256(TaskSpec.model_validate_json(row["task_spec"])),
        "runtime_sha256": canonical_sha256(json.loads(runtime)) if runtime else None,
        "oracle": outcomes["oracle"],
        "noop": outcomes["noop"],
        "oracle_reward": outcomes["oracle"]["reward"],
        "noop_reward": outcomes["noop"]["reward"],
        "backend": LOCAL["backend"],
        "image": entry["image"],
        "context_sha256": entry["context_sha256"],
        "slug": entry["slug"],
    }
    destination = output_root / f"{task['id']}.json"
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    LOGGER.info("sealed %s -> %s", task["id"], destination)
    return receipt


async def run_shard(rows: list[dict], output_root: Path, shard: int) -> dict:
    """Run every manifest row in this shard; seal each receipt, then the summary."""
    factories = await build_factories(rows)
    passed, failed = 0, 0
    for entry in rows:
        receipt = await control_row(entry, output_root, factories)
        if receipt["oracle_reward"] == ORACLE_REWARD and receipt["noop_reward"] == NOOP_REWARD:
            passed += 1
        else:
            failed += 1
            LOGGER.error(
                "control FAILED for %s: oracle=%s noop=%s",
                receipt["task_id"],
                receipt["oracle_reward"],
                receipt["noop_reward"],
            )
    summary = {"shard": shard, "rows": len(rows), "passed": passed, "failed": failed}
    (output_root / f"shard-{shard}-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    LOGGER.info("shard summary: %s", summary)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="The control rows manifest (local path or s3 URI).")
    parser.add_argument("--output-root", required=True, help="Where the per-row control receipts seal.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()

    if args.manifest.startswith("s3://"):
        configure_coreweave_s3()
    rows = row_manifest(args.manifest)
    shard_rows = [row for index, row in enumerate(rows) if index % args.shard_count == args.shard]
    LOGGER.info("shard %d/%d: %d of %d rows", args.shard, args.shard_count, len(shard_rows), len(rows))
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summary = asyncio.run(run_shard(shard_rows, output_root, args.shard))
    if summary["failed"]:
        raise SystemExit(f"shard {args.shard}: {summary['failed']} row(s) failed their fresh controls")


if __name__ == "__main__":
    main()
