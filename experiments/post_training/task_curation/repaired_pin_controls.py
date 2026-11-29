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
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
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


IMAGE_BACKEND_JOB_TTL = 1800
"""The maintained campaign image backend's child-job TTL (ingest_stages.backend's value)."""
IRIS_DISK_MB = 10240
"""The Iris image factory's child-job disk; the placement's storage envelope."""
IRIS_CONTROL_MACHINE = {
    "backend": "iris",
    "cpus": 2,
    "memory_mb": 4096,
    "storage_mb": None,
    "gpus": 0,
    "network": "allow",
    "user": None,
    # The child pods pull the multi-GB pinned images cold; 600 s expired
    # mid-pull in smoke18 (the machine-creation asyncio.timeout at
    # machines.py:177).
    "startup_timeout": 3600,
    "cleanup_timeout": 60,
}
"""The controls' task-machine template: the in-region Iris container machines on the
08a arm64 nodes (the maintained campaign route, pulling through the nodes'
ghcr-read-pull imagePullSecret); the rows' runtimes overlay their declared sizing."""
DAYTONA_CONTROL_MACHINE = {
    "backend": "daytona",
    "cpus": 2,
    "memory_mb": 4096,
    "storage_mb": 10240,
    "gpus": 0,
    "network": "allow",
    "user": None,
    "startup_timeout": 3600,
    "cleanup_timeout": 60,
}
"""The controls' verifier-machine template on the EVAL-declarative Daytona placement."""


def rollout_spec(row: dict) -> TaskRolloutSpec:
    """Lower one row with the task machine on the in-region Iris placement and the
    verifier on the EVAL-declarative Daytona placement."""
    assert platform.machine() in {
        "aarch64",
        "arm64",
    }, platform.machine()  # the job's Linux arm64 and the macOS rehearsal
    settings = rollout_spec_settings()
    settings["session"]["max_turns"] = 8
    # The graders' delivery + collect chains run minutes inside the arm64 task
    # images; the vendor default's 300 s verifier deadline expired there
    # (the next unexercised step after smoke19's scheduling fix).
    settings["session"]["verifier_timeout"] = 3600
    # The 2026-12-02 scheduling ruling: the Kueue wait must not consume the
    # attempt budget. The attempt covers the scheduling wait AND the execution,
    # so it carries the generous bound (hours); the scheduling wait is bounded
    # separately on the factory (also hours), and the graded execution gets
    # whatever remains of the attempt after the wait.
    settings["session"]["attempt_timeout"] = 21600
    dataset = json.loads(row["task_spec"])["source"]["dataset"]
    settings["task_machine_by_dataset"] = {dataset: dict(IRIS_CONTROL_MACHINE)}
    settings["verifier_machine_by_dataset"] = {dataset: dict(DAYTONA_CONTROL_MACHINE)}
    spec = TaskRolloutSpec.model_validate_json(bind_runtime(row, settings)["task_rollout_spec"])
    # The Iris placement's storage is the child job's factory disk (10240 MB),
    # which covers every row's declared runtime storage; the controller does not
    # advertise per-sandbox storage limits, so the declared value must not reach
    # the machine spec (the smoke16 finding: the Lego row's 5120 MB declared
    # storage refused the placement).
    declared = (json.loads(row["runtime"]).get("task_machine") or {}).get("storage_mb") if row.get("runtime") else None
    task_machine = spec.task_machine
    if task_machine is not None and task_machine.storage_mb is not None:
        assert (declared or 0) <= IRIS_DISK_MB, (spec.task.id, declared)
        spec = spec.model_copy(update={"task_machine": task_machine.model_copy(update={"storage_mb": None})})
    return spec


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


DELIVERED_SECRET_NAMES = ("DAYTONA_EVAL_API_KEY", "HF_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET")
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
    """The control factories: the task machines on the in-region Iris container
    placement (the maintained campaign route, CampaignMachines' image factory on the
    08a arm64 nodes, pulling through the nodes' ghcr-read-pull imagePullSecret) and
    the verifier on the EVAL-declarative Daytona placement.

    The EVAL factory is inlined rather than imported because acceptance_controls
    pulls the marin execution stack, whose jax dependency the vendor environment
    does not carry (the 2026-12-01 smoke10 finding).
    """
    bridge_delivered_secrets()
    # The maintained factory and its controller binding, imported directly:
    # ingest_stages.backend's module chain pulls the marin execution stack (jax),
    # which the vendor environment does not carry (the smoke15 finding). The
    # binding is campaign_machines' exact construction: the enclosing job's
    # controller with the maintained job TTL and no secret env.
    from iris.cluster.client.job_info import get_job_info  # noqa: PLC0415
    from shellbox.backends.iris.machine import IrisMachineFactory  # noqa: PLC0415

    job = get_job_info()
    image_factory = (
        # The rows' pinned images are arm64 (built for the GB200 fleet); the child
        # sandboxes must schedule on the GB200 nodes, not the 4x x86 CPU nodes the
        # cluster also runs (the smoke17 finding: a zone-level accelerator
        # constraint left the child eligible on the x86 hosts and the container
        # died at exec format). The workers carry pool attributes — pool=gb200 on
        # the arm64 nodes — and the factory's pool parameter emits exactly that
        # per-worker constraint.
        IrisMachineFactory(
            controller_url=job.controller_address,
            job_ttl=IMAGE_BACKEND_JOB_TTL,
            # The scheduling wait (the Kueue admission + the image pull) is
            # bounded separately from the attempt's execution budget: hours,
            # per the 2026-12-02 scheduling ruling.
            scheduling_timeout=7200,
            secret_env=None,
        )
        if job is not None and job.controller_address is not None
        else None
    )
    if image_factory is None:
        raise RuntimeError(
            "the control stage runs outside an Iris job; the in-region image backend needs the enclosing controller"
        )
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
    return {
        "iris": image_factory,
        "daytona": DaytonaMachineFactory(
            client_factory=connection.client_factory(), image_build=DaytonaImageBuild.DECLARATIVE
        ),
    }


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


async def control_row(entry: dict, output_root: Path, factories: dict, amd64_twins: dict) -> dict:
    """Run one row's fresh control pair and seal its receipt."""
    row = load_row_task(entry["repo"], entry["revision"], entry["task_id"])
    task = json.loads(row["task_spec"])
    for env in (task["environment_requirements"], task["grader"]["environment"]):
        if env.get("docker_image") != entry["image"]:
            raise ValueError(f"Row {task['id']} serves another image than its manifest entry")
    # The 2026-12-02 scheduling ruling: the children schedule on the x86 CPU
    # nodes, so each child runs the amd64 twin of its row's arm64 image. The
    # mapping comes from the launcher's twin build; a row whose image lacks an
    # amd64 manifest fails closed.
    twin = amd64_twins.get(entry["image"])
    if twin is None:
        raise RuntimeError(
            f"Row {task['id']}'s image has no amd64 manifest; the child cannot schedule on the x86 CPU nodes"
        )
    for env in (task["environment_requirements"], task["grader"]["environment"]):
        env["docker_image"] = twin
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
        "backend": "daytona",
        "image": entry["image"],
        "context_sha256": entry["context_sha256"],
        "slug": entry["slug"],
    }
    destination = output_root / f"{task['id']}.json"
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    LOGGER.info("sealed %s -> %s", task["id"], destination)
    return receipt


async def run_shard(rows: list[dict], output_root: Path, shard: int, twins_uri: str) -> dict:
    """Run every manifest row in this shard; seal each receipt, then the summary."""
    factories = await build_factories(rows)
    amd64_twins = json.loads(StoragePath(twins_uri).read_text()) if twins_uri else {}
    passed, failed = 0, 0
    for entry in rows:
        receipt = await control_row(entry, output_root, factories, amd64_twins)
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
    parser.add_argument("--amd64-twins", default="", help="The arm64->amd64 twin mapping URI.")
    args = parser.parse_args()

    if args.manifest.startswith("s3://"):
        configure_coreweave_s3()
    rows = row_manifest(args.manifest)
    shard_rows = [row for index, row in enumerate(rows) if index % args.shard_count == args.shard]
    LOGGER.info("shard %d/%d: %d of %d rows", args.shard, args.shard_count, len(shard_rows), len(rows))
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summary = asyncio.run(run_shard(shard_rows, output_root, args.shard, args.amd64_twins))
    if summary["failed"]:
        raise SystemExit(f"shard {args.shard}: {summary['failed']} row(s) failed their fresh controls")


if __name__ == "__main__":
    main()
