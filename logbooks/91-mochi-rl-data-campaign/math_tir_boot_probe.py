# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Boot the nine failed validation math_tir LOCAL machines on the qualified task image.

The September task-image pin lacked skopeo/bwrap/umoci, so every Ultra-Blends
math_tir row in the LR-study validation pool failed at factory create
(TaskMachineError, marin#12489). The November image and pre-Ray preflight
landed at f00c0df451; future arms inherit it. This probe verifies the actual
pinned validation rows now boot: it reads the pinned pool parquet in-region,
selects the nine dead math_tir rows, and boots each stored TaskRolloutSpec's
LOCAL machine through the same factory construction and boot path the campaign
engine uses, then runs a smoke command inside the sandbox. The task's own setup
commands run inside ``_prepare_machine``. No model, no grading, no training,
no checkpoint writes.
"""

import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from rolloutengine.cleanup import _Cleanup
from rolloutengine.machines import _prepare_machine
from rolloutengine.models import TaskRolloutSpec
from shellbox.backends.local.cgroup import LOCAL_CGROUP_POOL_SIZE
from shellbox.backends.local.disk import LocalDiskPool
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.machine import Backend, Command

POOL = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/validation-pool/2026.11.28.731/validation.parquet"
POOL_SHA256 = "cc5645c399e950a73688303899ff5c6cf10b01b8dec271c514b1d80427ade043"
DEAD_PREFIX = "nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir-"
REGISTRY_AUTH_SECRET = "GHCR_READ_PULL_DOCKER_CONFIG"
LOCAL_DISK_ROOT = "/var/lib/shellbox-disk-pool"
SMOKE_COMMAND = ("sh", "-c", "uname -m && python3 -c 'print(2 + 2)'")
MAX_CONCURRENT = 3


def campaign_local_factory() -> LocalMachineFactory:
    """Build the LOCAL factory exactly as the campaign's task_sessions binding constructs it.

    Mirrors marinskyrl.task_machine_factories for the LOCAL backend: campaign.py sets
    ``task_sessions.local = {"disk_root": "/var/lib/shellbox-disk-pool", "registry_auth_secret":
    "GHCR_READ_PULL_DOCKER_CONFIG"}``, and the factory takes the cgroup pool default. All rows
    declare ``storage_mb=null``, so a disk pool that cannot initialize on this worker is not a
    boot failure; every row's prepare pulls the digest-pinned image from GHCR with the
    read-only pull credential.
    """
    secret = require_secret(REGISTRY_AUTH_SECRET)
    directory = Path(tempfile.mkdtemp(prefix="shellbox-registry-auth-"))
    authfile = directory / "auth.json"
    authfile.write_text(secret)
    authfile.chmod(0o600)
    disk_pool = None
    if Path(LOCAL_DISK_ROOT).exists():
        try:
            disk_pool = LocalDiskPool(Path(LOCAL_DISK_ROOT))
        except Exception as error:
            print(f"LOCAL disk pool unavailable (rows declare storage_mb=null): {error}")
            disk_pool = None
    return LocalMachineFactory(
        disk_pool=disk_pool,
        cgroup_pool_size=LOCAL_CGROUP_POOL_SIZE,
        authfile=authfile,
    )


def task_image_tools() -> dict:
    """Record the task image's LOCAL toolchain — the thing that was missing in September."""
    tools = {}
    for tool in ("bwrap", "skopeo", "umoci"):
        located = subprocess.run(["sh", "-c", f"command -v {tool}"], capture_output=True, text=True)
        version = subprocess.run([tool, "--version"], capture_output=True, text=True)
        tools[tool] = {"path": located.stdout.strip() or None, "version": version.stdout.strip() or None}
    return tools


def read_dead_rows() -> tuple[list[dict], str]:
    """Read the pinned validation parquet in-region and select the nine failed math_tir rows."""
    local = Path(tempfile.mkdtemp(prefix="math-tir-probe-")) / "validation.parquet"
    StoragePath(POOL).download_to(str(local))
    digest = hashlib.file_digest(local.open("rb"), "sha256").hexdigest()
    if digest != POOL_SHA256:
        raise RuntimeError(f"Pinned pool parquet changed: expected {POOL_SHA256}, found {digest}")
    rows = [row for row in pq.read_table(local).to_pylist() if str(row["id"]).startswith(DEAD_PREFIX)]
    return rows, digest


async def boot_one(row: dict, factories: dict, index: int) -> dict:
    """Prepare, create and smoke-test one dead row's LOCAL machine through the engine's own path."""
    task_id = str(row["id"])
    result = {
        "task_id": task_id,
        "index": index,
        "state": "failed",
        "prepare_seconds": None,
        "smoke_exit_code": None,
        "smoke_reason": None,
        "smoke_stdout": None,
        "smoke_stderr": None,
        "error": None,
    }
    started = time.monotonic()
    try:
        spec = TaskRolloutSpec.model_validate_json(row["task_rollout_spec"])
        if spec.task_machine is None or spec.task_machine.backend != Backend.LOCAL:
            result["error"] = f"stored spec has no LOCAL task machine: {spec.task_machine!r}"
            return result
        task = spec.task
        cleanup = _Cleanup(120.0)
        async with AsyncExitStack() as owned:
            machine = await _prepare_machine(
                task.environment_requirements,
                spec.task_machine,
                task.resources.all + task.resources.worker,
                factories,
                cleanup,
                owned,
            )
            if machine is None:
                result["error"] = "prepare returned no machine"
                return result
            result["prepare_seconds"] = time.monotonic() - started
            outcome = await machine.run(Command(SMOKE_COMMAND, timeout=60.0))
            result["smoke_exit_code"] = outcome.exit_code
            result["smoke_reason"] = outcome.reason.value if hasattr(outcome.reason, "value") else str(outcome.reason)
            result["smoke_stdout"] = outcome.stdout.decode(errors="replace")[:2000]
            result["smoke_stderr"] = outcome.stderr.decode(errors="replace")[:2000]
            if outcome.exit_code != 0:
                result["error"] = f"smoke command failed: exit={outcome.exit_code}, reason={result['smoke_reason']}"
                return result
            result["state"] = "succeeded"
            return result
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    finally:
        result["total_seconds"] = time.monotonic() - started


async def main_async() -> dict:
    tools = task_image_tools()
    missing = [name for name, tool in tools.items() if tool["path"] is None]
    report = {
        "probe": "math_tir_local_boot_probe",
        "purpose": "Verify the nine failed validation math_tir rows boot on the qualified November task image (#12489).",
        "source_commit": os.environ.get("GIT_COMMIT"),
        "architecture": platform.machine(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "tools": tools,
        "pool_uri": POOL,
        "pool_sha256": POOL_SHA256,
        "rows": [],
        "state": "failed",
    }
    if missing:
        report["error"] = f"Task image LOCAL toolchain incomplete: missing {missing}"
        return report
    rows, digest = read_dead_rows()
    report["pool_sha256"] = digest
    report["selected_rows"] = len(rows)
    if len(rows) != 9:
        report["error"] = f"Expected exactly 9 dead math_tir rows in the pinned pool, found {len(rows)}"
        return report
    for row in rows:
        # Match the pool's own admission check (campaign_data.retained_task):
        # sha256 over the literal retained task_spec bytes, not a re-serialization.
        expected = hashlib.sha256(row["task_spec"].encode()).hexdigest()
        if expected != row["task_sha256"]:
            raise RuntimeError(f"Pool row {row['id']} task_spec hash mismatch: {expected} != {row['task_sha256']}")
    factories = {Backend.LOCAL: campaign_local_factory()}
    results = []
    for start in range(0, len(rows), MAX_CONCURRENT):
        batch = [
            asyncio.ensure_future(boot_one(row, factories, index))
            for index, row in enumerate(rows[start : start + MAX_CONCURRENT], start)
        ]
        results.extend(await asyncio.gather(*batch))
    report["rows"] = results
    report["state"] = "succeeded" if all(r["state"] == "succeeded" for r in results) else "failed"
    return report


def main() -> None:
    configure_coreweave_s3()
    report = asyncio.run(main_async())
    output = Path(os.environ["IRIS_OUTPUT_DIR"])
    (output / "math-tir-boot-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"state": report["state"], "rows": len(report.get("rows") or []), "error": report.get("error")}))
    if report["state"] != "succeeded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
