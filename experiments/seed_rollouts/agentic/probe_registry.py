# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe whether each Daytona account can build a sandbox from a CoreWeave registry image.

The DATA account's failed snapshots all fail the same way: the provider's runner cannot verify the
certificate of CoreWeave's image registry (``x509: certificate is valid for ...``), so a snapshot
built from one of those images never becomes active. That decides where a seed-task shard can run:
a task image that lives in CoreWeave's registry needs an account whose runners can pull it.

This creates one machine per account and build mode from a digest-pinned CoreWeave registry image and
reports what the provider did. Fill ``IMAGE`` from a failed snapshot's ``error_reason``.

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name daytona-registry-probe \
      --cpu 4 --memory 16GB --disk 50GB --enable-extra-resources --priority interactive \
      --egress-policy egress_policy_cluster --secret-behavior isolate \
      --secret-ref secret/tasks/users/me/daytona --secret-ref secret/tasks/users/me/rl --extra daytona \
      --no-wait -- uv run --no-sync python experiments/seed_rollouts/agentic/probe_registry.py
"""

import asyncio
import json
import logging
import time

from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, Command, CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from taskcompendium.models import EnvironmentRequirements

logging.basicConfig(level=logging.WARNING)

ACCOUNTS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}
# A CoreWeave registry image whose snapshot build failed in the DATA account.
IMAGE = (
    "envreg.208261-marin-gpu.coreweave.app/capability-infra/taskforge-authored"
    "@sha256:4db9833fa417b12079ebb75f35f0b83f7769dad0575e7adbefe06824cca664b2"
)
TOOLS = "id -u; command -v python3; uname -m"


def requirements() -> EnvironmentRequirements:
    """A digest-pinned registry image on an allow-network, Linux-process task machine."""
    return EnvironmentRequirements(
        docker_image=IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        network=NetworkPolicy.ALLOW,
    )


async def probe(account: str, key_env: str, mode: str) -> dict:
    """Create one machine from the registry image and report the provider's answer."""
    config = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": key_env, "image_build": mode}},
    )
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=4,
        memory_mb=8192,
        storage_mb=10240,
        gpus=0,
        startup_timeout=900,
        cleanup_timeout=60,
    )
    report: dict = {"account": account, "mode": mode, "image": IMAGE.split("/")[-1][:40]}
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
        report["error"] = str(error)[:900]
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


async def main() -> None:
    for account, key_env in ACCOUNTS.items():
        for mode in ("snapshot", "declarative"):
            print(json.dumps(await probe(account, key_env, mode), sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
