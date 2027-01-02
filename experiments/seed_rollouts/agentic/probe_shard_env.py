# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe the machines one shard's tasks declare: build each environment in an account and report what happened.

When a shard's every attempt fails at sandbox create, the question is whether the account can build that
shard's images at all. This reads a shard from the published manifest, reads its tasks' own environments
from the pool, and creates one machine per distinct environment through Shellbox's Daytona factory,
printing the provider's whole exception chain so the actual reason is not hidden behind a wrapper.

    uv run --no-sync python experiments/seed_rollouts/agentic/probe_shard_env.py \
      --manifest s3://.../manifest.parquet --shard p1-cli_gym__amazon-ergo-1.0__pi__shard__000 \
      --org data --mode declarative --limit 3
"""

import argparse
import asyncio
import json
import logging
import time

import pyarrow.parquet as pq
from marin.rollouts import shards as shard_driver
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, Command, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from taskcompendium.evaluation.corpus import parquet_rows

logging.basicConfig(level=logging.WARNING)

ORG_KEYS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}
POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v2.parquet"
PROBE = "id -u; command -v python3; uname -m"


def shard_row(manifest: str, shard_id: str) -> shard_driver.ShardRow:
    """The manifest row of one shard."""
    with StoragePath(manifest).open("rb") as handle:
        rows = pq.read_table(handle).to_pylist()
    for row in rows:
        if row["shard_id"] == shard_id:
            return shard_driver.ShardRow.model_validate(row)
    raise KeyError(f"No shard {shard_id} in {manifest}")


def environments(shard: shard_driver.ShardRow, limit: int) -> list[dict]:
    """The distinct environments of the shard's first tasks, with the task that declares each."""
    wanted = set(shard.task_keys[: max(limit * 4, 8)])
    seen: dict[str, dict] = {}
    columns = ("POOL_TASK_KEY", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR")
    for row in parquet_rows(StoragePath(POOL), columns=columns):
        if row["POOL_TASK_KEY"] in wanted and row["ENVIRONMENT"] not in seen:
            seen[row["ENVIRONMENT"]] = row
    return list(seen.values())[:limit]


def describe(error: BaseException) -> dict:
    """An exception and every cause behind it, which is where a provider's own words live."""
    chain = []
    current: BaseException | None = error
    while current is not None and len(chain) < 6:
        chain.append({"type": type(current).__name__, "error": str(current)[:800]})
        current = current.__cause__ or current.__context__
    return chain


async def create(row: dict, *, org: str, mode: str) -> dict:
    """Create one machine from a pool row exactly as the shard driver stages it, and report what happened."""
    requirements = shard_driver.environment_requirements(row["ENVIRONMENT"], row["ENVIRONMENT_FILES"], row["WORKDIR"])
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=4,
        memory_mb=8192,
        storage_mb=10240,
        gpus=0,
        startup_timeout=900,
        cleanup_timeout=60,
    )
    config = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": ORG_KEYS[org], "image_build": mode}},
    )
    source = requirements.docker_build or requirements.docker_image
    report: dict = {"org": org, "mode": mode, "source": type(source).__name__}
    started = time.monotonic()
    try:
        async with config.context(cleanup_timeout=60) as machines:
            machine = await machines.create_machine(machine_spec(requirements, runtime))
            try:
                tools = await machine.run(Command(argv=("sh", "-lc", PROBE), user="root", timeout=120))
                report["create"] = "ok"
                report["tools"] = tools.stdout.decode().strip()
            finally:
                await machine.close()
    except Exception as error:
        report["create"] = "failed"
        report["chain"] = describe(error)
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Dispatchable manifest parquet.")
    parser.add_argument("--shard", required=True, action="append", help="Shard id to probe; repeatable.")
    parser.add_argument("--org", required=True, choices=sorted(ORG_KEYS), help="Daytona account.")
    parser.add_argument("--mode", default="declarative", help="Daytona image build mode.")
    parser.add_argument("--limit", type=int, default=3, help="How many distinct environments to try.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    for shard_id in arguments.shard:
        shard = shard_row(arguments.manifest, shard_id)
        for entry in environments(shard, arguments.limit):
            report = await create(entry, org=arguments.org, mode=arguments.mode)
            staged = entry["ENVIRONMENT_FILES"] or ""
            print(
                json.dumps(
                    {
                        "shard": shard_id,
                        "task": entry["POOL_TASK_KEY"],
                        "environment_files_bytes": len(staged),
                        "environment_files": staged[:300],
                        "environment": entry["ENVIRONMENT"][:400],
                        **report,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )


if __name__ == "__main__":
    asyncio.run(main())
