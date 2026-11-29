# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise LOCAL cgroup reuse on the affected ARM kernel without training."""

import argparse
import asyncio
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from shellbox.backends.local.cgroup import MachineCgroup, delegated_cgroup_parent
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.machine import Command, HostImage, MachineSpec

POOL_CAPACITY = 16
CONCURRENT_MACHINES = 8
SAMPLE_INTERVAL = 60
WARMUP = 5 * 60


def counters(path: Path) -> dict[str, int]:
    return {name: int(value) for name, value in (line.split() for line in path.read_text().splitlines())}


def write_fixture(path: Path, index: int) -> bytes:
    payload = bytes([index % 256]) * os.sysconf("SC_PAGE_SIZE")
    with path.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return payload


async def exercise(factory: LocalMachineFactory, cache: Path, index: int) -> None:
    path = cache / f"input-{index}"
    payload = write_fixture(path, index)
    machine = await factory.create(MachineSpec(HostImage(), cpus=1, memory_mb=128 if index % 2 else 256))
    try:
        result = await machine.run(
            Command(
                (
                    "python3",
                    "-c",
                    "import pathlib,sys; sys.stdout.buffer.write(pathlib.Path(sys.argv[1]).read_bytes())",
                    str(path),
                ),
                timeout=30,
            )
        )
        if result.exit_code != 0 or result.stdout != payload:
            raise RuntimeError(f"Fixture read failed for machine {index}: exit={result.exit_code}")
    finally:
        await machine.close()


def scope_zombies(scope: Path) -> list[int]:
    zombies = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if scope.name not in (process / "cgroup").read_text():
                continue
            state = (process / "stat").read_text().rsplit(") ", 1)[1].split()[0]
        except FileNotFoundError:
            continue
        if state == "Z":
            zombies.append(int(process.name))
    return sorted(zombies)


async def soak(minutes: int, expected_kernel: str, implementation_sha: str) -> None:
    identity = {
        "architecture": platform.machine(),
        "kernel": platform.release(),
        "source": os.environ["GIT_COMMIT"],
        "implementation_sha": implementation_sha,
        "pool_capacity": POOL_CAPACITY,
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "concurrent_machines": CONCURRENT_MACHINES,
        "requested_post_warmup_minutes": minutes,
        "planned_wall_minutes": minutes + (WARMUP + SAMPLE_INTERVAL) / 60,
    }
    if identity["architecture"] != "aarch64" or not identity["kernel"].startswith(expected_kernel):
        raise RuntimeError(f"This is not the affected ARM kernel: {identity}")
    output = Path(os.environ["IRIS_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "identity.json").write_text(json.dumps(identity, indent=2))
    parent = delegated_cgroup_parent()
    if parent is None:
        raise RuntimeError("The stress job requires delegated cgroup v2")
    scope = parent / f"shellbox-soak-{uuid4().hex}"
    scope.mkdir()
    start = time.monotonic()
    completed = 0
    next_sample = 0.0
    observations = []
    try:
        with (
            tempfile.TemporaryDirectory(prefix="shellbox-soak-") as directory,
            (output / "samples.jsonl").open("w") as journal,
        ):
            cache = Path(directory)
            factory = LocalMachineFactory(cgroup_parent=scope, read_only=(cache,), cgroup_pool_size=POOL_CAPACITY)
            while time.monotonic() - start < WARMUP + minutes * 60 + SAMPLE_INTERVAL:
                await asyncio.gather(
                    *(exercise(factory, cache, index) for index in range(completed, completed + CONCURRENT_MACHINES))
                )
                completed += CONCURRENT_MACHINES
                elapsed = time.monotonic() - start
                if elapsed < next_sample:
                    continue
                sample = {
                    "elapsed": elapsed,
                    "unix_time": time.time(),
                    "machines_completed": completed,
                    "scope": counters(scope / "cgroup.stat"),
                    "scope_zombies": scope_zombies(scope),
                    "scope_live_pids": sorted(
                        {int(pid) for path in scope.rglob("cgroup.procs") for pid in path.read_text().split()}
                    ),
                    "scope_memory": counters(scope / "memory.stat"),
                    "container_memory": counters(parent / "memory.stat"),
                }
                observations.append(sample)
                journal.write(json.dumps(sample) + "\n")
                journal.flush()
                print(json.dumps(sample), flush=True)
                if elapsed >= WARMUP:
                    if sample["scope_memory"]["file"] < identity["page_size"]:
                        raise RuntimeError("The fixture did not retain machine-charged file-cache pages")
                    if sample["scope"]["nr_dying_subsys_memory"] > POOL_CAPACITY:
                        raise RuntimeError("Dying memory groups exceeded the bounded pool")
                    if sample["scope"]["nr_dying_descendants"] > 2 * POOL_CAPACITY:
                        raise RuntimeError("Dying descendants exceeded the regression bound")
                next_sample = elapsed + SAMPLE_INTERVAL
            late = [row for row in observations if row["elapsed"] >= WARMUP]
            span = late[-1]["elapsed"] - late[0]["elapsed"] if len(late) > 1 else 0
            summary = {
                **identity,
                "state": "completed",
                "machines_completed": completed,
                "observed_minutes": (time.monotonic() - start) / 60,
                "post_warmup_observation_seconds": span,
                "dying_memory_range": [
                    min(row["scope"]["nr_dying_subsys_memory"] for row in late),
                    max(row["scope"]["nr_dying_subsys_memory"] for row in late),
                ],
                "dying_total_range": [
                    min(row["scope"]["nr_dying_descendants"] for row in late),
                    max(row["scope"]["nr_dying_descendants"] for row in late),
                ],
                "scope_percpu_bytes_first_last": [late[0]["scope_memory"]["percpu"], late[-1]["scope_memory"]["percpu"]],
                "scope_online_range": [
                    min(row["scope"]["nr_descendants"] for row in late),
                    max(row["scope"]["nr_descendants"] for row in late),
                ],
                "launch_gate": "Coordinator reviews the complete series; execution success alone is not qualification",
            }
            if span < minutes * 60:
                raise RuntimeError("Insufficient post-warmup observations")
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
    except BaseException as error:
        (output / "failure.json").write_text(
            json.dumps(
                {**identity, "machines_completed": completed, "error_type": type(error).__name__, "error": str(error)},
                indent=2,
            )
        )
        raise
    finally:
        for path in scope.glob("shellbox-*"):
            await MachineCgroup(path).close()
        scope.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minutes", type=int, required=True, help="Required observation minutes AFTER the five-minute warmup"
    )
    parser.add_argument("--expected-kernel", required=True)
    parser.add_argument("--implementation-sha", required=True)
    args = parser.parse_args()
    if args.minutes < 66:
        raise ValueError("At least 66 post-warmup minutes are required")
    asyncio.run(soak(args.minutes, args.expected_kernel, args.implementation_sha))


if __name__ == "__main__":
    main()
