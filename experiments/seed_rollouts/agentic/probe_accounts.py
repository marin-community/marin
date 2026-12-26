# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose Daytona sandbox creation in one account and image-build mode, through Shellbox only.

The seed-task program's first blocker was a permanent 400 on create in the 02a DATA org while
rno2a built the same images. This job reproduces the driver's own request through Shellbox's
Daytona factory, never the raw SDK, and reports the live quota, the account's snapshot inventory,
and the create outcome per account and build mode. It never prints key material: a Daytona
error's message carries only the provider's own validation text.

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name daytona-probe-02a \
      --cpu 4 --memory 16GB --disk 50GB --priority interactive --egress-policy egress_policy_cluster \
      --secret-behavior isolate --secret-ref secret/tasks/users/me/daytona \
      --secret-ref secret/tasks/users/me/rl --extra daytona --no-wait -- \
      uv run --no-sync python experiments/seed_rollouts/agentic/probe_accounts.py
"""

import asyncio
import base64
import json
import logging
import time
from datetime import UTC, datetime

from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.snapshot import FAILED_SNAPSHOT_STATES, classify_inventory, list_snapshots
from shellbox.backends.daytona.usage import SandboxProfile, account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS
from shellbox.deployment import ShellboxConfig
from shellbox.image import DOCKERFILE, DockerBuildContext, InlineFile, TaskResource
from shellbox.machine import Backend, Command, CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from taskcompendium.models import EnvironmentRequirements

logging.basicConfig(level=logging.WARNING)

ACCOUNTS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}
# The driver's own task machine, and the smaller shape teacher-fleet's create probe used.
SHAPES = {"driver-4x8x10": (4, 8192, 10240), "small-2x4x8": (2, 4096, 8192)}
DOCKERFILE_TEXT = "FROM python:3.12-slim\nRUN python3 -c 'print(1)'\n"
TOOLS = "command -v pi; command -v node; command -v python3; uname -m"


def requirements() -> EnvironmentRequirements:
    """A Docker build context on an allow-network, Linux-process task machine, as a Dockerfile row is."""
    return EnvironmentRequirements(
        docker_build=DockerBuildContext(
            files=(
                TaskResource(
                    path=DOCKERFILE,
                    source=InlineFile(content_base64=base64.b64encode(DOCKERFILE_TEXT.encode()).decode()),
                ),
            )
        ),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        network=NetworkPolicy.ALLOW,
    )


async def quota(account: str, key_env: str) -> dict:
    """Read the account's live inventory against its recorded quota, and its snapshot inventory."""
    api_key = get_secret(key_env)
    if not api_key:
        return {"account": account, "present": False}
    connection = DaytonaConnection(api_key=api_key)
    usage = await account_usage(connection, ACCOUNT_LIMITS[account])
    report = usage_report(usage, SandboxProfile(cpu=4, memory_gib=8, disk_gib=10), headroom=0.2)
    async with connection.client_factory()() as client:
        snapshots = await list_snapshots(client)
    classes = classify_inventory(snapshots, now=datetime.now(UTC))
    return {
        "account": account,
        "present": True,
        "sandboxes": report["sandboxes"],
        "regions": {
            name: {
                "sandboxes": region["sandboxes"],
                "resources": region["resources"],
                "max_concurrency": region["max_concurrency"]["limit"],
            }
            for name, region in report["regions"].items()
        },
        "snapshots": {
            "total": len(snapshots),
            "by_class": {name: sum(1 for value in classes.values() if value == name) for name in set(classes.values())},
            "failed": sorted(s.name for s in snapshots if s.state in FAILED_SNAPSHOT_STATES),
        },
    }


async def probe(account: str, key_env: str, mode: str, shape: str, cpus: int, memory_mb: int, storage_mb: int) -> dict:
    """Create one machine through the factory and report what the provider did."""
    config = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": key_env, "image_build": mode}},
    )
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=cpus,
        memory_mb=memory_mb,
        storage_mb=storage_mb,
        gpus=0,
        startup_timeout=900,
        cleanup_timeout=60,
    )
    report: dict = {"account": account, "mode": mode, "shape": shape, "storage_mb": storage_mb}
    started = time.monotonic()
    try:
        async with config.context(cleanup_timeout=60) as machines:
            machine = await machines.create_machine(machine_spec(requirements(), runtime))
            try:
                tools = await machine.run(Command(argv=("sh", "-lc", TOOLS), user="root", timeout=120))
                report["create"] = "ok"
                report["tools"] = tools.stdout.decode().strip()
                report["tools_exit"] = tools.exit_code
            finally:
                await machine.close()
    except Exception as error:
        report["create"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)[:1500]
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


async def main() -> None:
    for account, key_env in ACCOUNTS.items():
        print(json.dumps(await quota(account, key_env), sort_keys=True), flush=True)
    for account, key_env in ACCOUNTS.items():
        for mode in ("snapshot", "declarative"):
            for shape, (cpus, memory_mb, storage_mb) in SHAPES.items():
                report = await probe(account, key_env, mode, shape, cpus, memory_mb, storage_mb)
                print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
