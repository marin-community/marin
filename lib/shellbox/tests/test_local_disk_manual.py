# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real XFS project-quota enforcement; run explicitly in a privileged Linux worker.

The suite needs an XFS filesystem mounted with ``prjquota`` for its own roots;
``XFS_PROJECT_QUOTA_VOLUME`` names that mount point. Run it by hand from the
repository root:

    XFS_PROJECT_QUOTA_VOLUME=/mnt/xfs-quota-test uv run --no-sync --package marin-shellbox \\
        pytest -o addopts='' -m manual lib/shellbox/tests/test_local_disk_manual.py
"""

import asyncio
import errno
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from shellbox.backends.local import disk_lifecycle
from shellbox.backends.local.cgroup import delegated_cgroup_parent
from shellbox.backends.local.disk import LocalDiskPool, verified_local_disk_pool
from shellbox.backends.local.disk_lifecycle import MEBIBYTE
from shellbox.backends.local.machine import LocalMachineFactory, matches_local_environment
from shellbox.machine import (
    Command,
    ExitReason,
    MachineDiskFull,
    MachineSpec,
    MachineTerminated,
    UnsupportedMachineSpec,
)

pytestmark = [
    pytest.mark.manual,
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform != "linux", reason="LOCAL XFS project quotas require a privileged Linux worker"),
]

# XFS can fail a large write with a usable tail block remaining. Exhaust that
# tail in the guest before asserting a failed command at the actual limit.
# Keep diagnostics off quota-backed spools: closing a nonempty spool would free
# its blocks before the host observes the final quota state.
OVERFLOW_SCRIPT = (
    '/bin/dd if=/dev/zero of="$1" bs=1048576 count=128 2>/dev/null; '
    'while :; do /bin/dd if=/dev/zero bs=1 count=1024 >> "$1" 2>/dev/null || exit; done'
)
XFS_PROJECT_QUOTA_VOLUME = Path(os.environ.get("XFS_PROJECT_QUOTA_VOLUME", "/mnt/xfs-quota-test"))


def _xfs_volume(tmp_path: Path) -> Path:
    if not XFS_PROJECT_QUOTA_VOLUME.is_dir():
        pytest.skip("Set XFS_PROJECT_QUOTA_VOLUME to an XFS prjquota mount for this suite")
    return XFS_PROJECT_QUOTA_VOLUME / tmp_path.name


@dataclass(frozen=True)
class DiskState:
    """What one pool's filesystem holds."""

    allocations: tuple[str, ...] = ()
    projects: tuple[int, ...] = ()


def disk_state(root: Path) -> DiskState:
    """Live allocations and the project IDs still stamped on them."""
    allocations = sorted(root.glob(f"{disk_lifecycle.ALLOCATION_PREFIX}*"))
    return DiskState(
        allocations=tuple(str(path) for path in allocations),
        projects=tuple(sorted(disk_lifecycle.project_attributes(path).project for path in allocations)),
    )


def claimed_projects(pool: LocalDiskPool) -> set[int]:
    """The project IDs the filesystem's registry still reserves, across every pool on it."""
    return set(disk_lifecycle.claimed_allocations(pool.registry))


async def test_local_disk_verified_pool_is_shared_by_concurrent_host_requests(tmp_path):
    root = _xfs_volume(tmp_path) / "disks"
    first, second = await asyncio.gather(
        asyncio.to_thread(verified_local_disk_pool, root), asyncio.to_thread(verified_local_disk_pool, root)
    )
    assert first is second
    assert disk_state(first.root) == DiskState()


async def test_local_disk_pool_rejects_non_prjquota_root(tmp_path):
    # A worker whose only writable filesystem is not XFS has no project quotas.
    elsewhere = tmp_path / "not-xfs"
    elsewhere.mkdir()
    subprocess.run(["mount", "-t", "tmpfs", "tmpfs", str(elsewhere)], check=True)
    try:
        with pytest.raises(UnsupportedMachineSpec, match="prjquota"):
            LocalDiskPool(elsewhere / "disks")
    finally:
        subprocess.run(["umount", str(elsewhere)], capture_output=True)


async def test_local_disk_allocation_stamps_project_and_inheritance(tmp_path):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    disk = pool.create(64)
    try:
        # The quota charges only entries created below a stamped directory;
        # a guest write inherits the project through PROJINHERIT.
        attributes = disk_lifecycle.project_attributes(disk.directory)
        assert (attributes.project, bool(attributes.xflags & disk_lifecycle.FS_XFLAG_PROJINHERIT)) == (
            disk.project,
            True,
        )
        (disk.data / "guest-file").write_text("charged")
        assert disk_lifecycle.project_attributes(disk.data / "guest-file").project == disk.project
    finally:
        disk.close()
    assert disk_state(pool.root) == DiskState()
    assert disk.project not in claimed_projects(pool)


async def test_local_disk_two_pools_on_one_filesystem_never_collide(tmp_path):
    """Two independent pools on one XFS filesystem own different projects and limits."""
    volume = _xfs_volume(tmp_path)
    first = LocalDiskPool(volume / "first" / "disks")
    second = LocalDiskPool(volume / "second" / "disks")
    left = first.create(64)
    right = second.create(64)
    try:
        # Both pools draw from the one registry their shared filesystem owns.
        assert first.registry == second.registry
        assert left.project != right.project
        assert disk_lifecycle.project_attributes(left.data).project == left.project
        assert disk_lifecycle.project_attributes(right.data).project == right.project
        # Releasing one pool's allocation neither clears the other's limit nor
        # frees its project.
        left.close()
        assert not left.directory.exists()
        assert disk_lifecycle.project_attributes(right.data).project == right.project
        with pytest.raises(OSError) as exhausted:
            with (right.data / "overflow").open("wb", buffering=0) as output:
                for _ in range(65):
                    output.write(bytes(MEBIBYTE))
        assert exhausted.value.errno in (errno.ENOSPC, errno.EDQUOT)
        # The freed project returns to the filesystem's pool and is never
        # handed out for the survivor.
        reused = first.create(64)
        try:
            assert reused.project != right.project
            assert disk_lifecycle.project_attributes(right.data).project == right.project
        finally:
            reused.close()
    finally:
        if right.directory.exists():
            right.close()
    assert disk_state(first.root) == DiskState()
    assert disk_state(second.root) == DiskState()
    assert claimed_projects(first) == set()


@pytest.mark.parametrize("path", ["/app/fill", "/tmp/fill", "/dev/shm/fill"])
async def test_local_disk_overflow_returns_failure_and_neighbor_survives(tmp_path, executable_oci_image, path):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    spec = MachineSpec(executable_oci_image, workdir="/app", storage_mb=64)
    assert not matches_local_environment(spec)
    assert factory.matches(spec)
    machine = await factory.create(spec)
    neighbor = await factory.create(replace(spec, storage_mb=96))
    try:
        made = await machine.run(Command(("/bin/mkdir", "-p", str(Path(path).parent))))
        assert made.exit_code == 0
        result = await machine.run(Command(("/bin/sh", "-c", OVERFLOW_SCRIPT, "sh", path)))
        assert result.exit_code != 0
        session = await machine.open_process(Command(("/bin/rm", path)))
        try:
            assert await session.wait() == 0
        finally:
            await session.close()
        assert (await machine.run(Command(("/bin/true",)))).exit_code == 0
        result = await neighbor.run(Command(("/bin/sh", "-c", "echo retained > /app/answer; cat /app/answer")))
        assert (result.exit_code, result.stdout) == (0, b"retained\n")
    finally:
        await asyncio.gather(machine.close(), neighbor.close())
    assert disk_state(root) == DiskState()


async def test_local_disk_startup_reclaims_crashed_owner_and_keeps_live_neighbor(tmp_path):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    crashed = pool.create(64)
    neighbor = pool.create(64)
    try:
        (neighbor.data / "answer").write_text("preserved")
        crashed.lease.close()  # The owner died; the kernel released its flock.
        LocalDiskPool(pool.root)
        assert not crashed.directory.exists()
        assert crashed.project not in claimed_projects(pool)
        assert (neighbor.data / "answer").read_text() == "preserved"
    finally:
        neighbor.close()
    assert disk_state(pool.root) == DiskState()


async def test_local_disk_owner_crash_triggers_pool_reclaim(tmp_path):
    root = _xfs_volume(tmp_path) / "disks"
    program = (
        "import os\nfrom pathlib import Path\n"
        "from shellbox.backends.local.disk import LocalDiskPool\n"
        f"disk = LocalDiskPool(Path({str(root)!r})).create(64)\n"
        "print(disk.directory, flush=True)\nos._exit(0)\n"
    )
    process = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", program], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert Path(process.stdout.strip()).exists()
    LocalDiskPool(root)
    assert disk_state(root) == DiskState()


async def test_local_disk_stdin_exhaustion_reports_a_full_machine(tmp_path, executable_oci_image):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        with pytest.raises(MachineDiskFull):
            await machine.run(Command(("/bin/cat",), stdin=bytes(96 * MEBIBYTE)))
        result = await machine.run(Command(("/bin/sh", "-c", "echo recovered")))
        assert (result.exit_code, result.stdout) == (0, b"recovered\n")
    finally:
        await machine.close()
    assert disk_state(root) == DiskState()


async def test_local_disk_command_timeout_releases_spools_before_reclaim(tmp_path, executable_oci_image, monkeypatch):
    monkeypatch.setattr("shellbox.backends.local.machine.delegated_cgroup_parent", lambda: None)
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    factory = LocalMachineFactory(disk_root=pool.root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        result = await machine.run(Command(("/bin/sleep", "60"), timeout=1))
        assert result.reason is ExitReason.TIMED_OUT
    finally:
        await machine.close()
    assert disk_state(pool.root) == DiskState()


async def test_local_disk_expired_sandbox_releases_quota_binding(tmp_path, executable_oci_image):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    factory = LocalMachineFactory(disk_root=pool.root, image_cache=tmp_path / "images", ttl=0.1)
    machine = await factory.create(MachineSpec(executable_oci_image, storage_mb=64))
    try:
        with pytest.raises(MachineTerminated):
            await machine.run(Command(("/bin/sleep", "3600")))
    finally:
        await machine.close()
    assert disk_state(pool.root) == DiskState()


async def test_local_disk_image_cache_inside_a_quota_allocation_releases_cleanly(tmp_path, executable_oci_image):
    volume = _xfs_volume(tmp_path)
    cache_pool = LocalDiskPool(volume / "cache-disks")
    cache_disk = cache_pool.create(128)
    root = volume / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=cache_disk.data / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        assert (await machine.run(Command(("/bin/true",)))).exit_code == 0
    finally:
        await machine.close()
        cache_disk.close()
    assert disk_state(root) == DiskState()
    assert disk_state(cache_pool.root) == DiskState()


async def test_local_disk_exhaustion_does_not_prevent_command_quiescence(tmp_path, executable_oci_image):
    parent = delegated_cgroup_parent()
    if parent is None:
        pytest.skip("Command quiescence requires a delegated worker cgroup")
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    factory = LocalMachineFactory(disk_root=pool.root, image_cache=tmp_path / "images", cgroup_parent=parent)
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        result = await machine.run(
            Command(("/bin/sh", "-c", "sleep 60 & echo $! > /app/pid; " + OVERFLOW_SCRIPT, "sh", "/app/fill"))
        )
        assert result.exit_code != 0
        await machine.quiesce_commands()
        session = await machine.open_process(Command(("/bin/sh", "-c", 'kill -0 "$(cat /app/pid)"')))
        try:
            assert await session.wait() != 0
        finally:
            await session.close()
    finally:
        await machine.close()
    assert disk_state(pool.root) == DiskState()
