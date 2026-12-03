# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real XFS project-quota enforcement; run explicitly in a privileged Linux worker."""

import asyncio
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from shellbox.backends.local import disk_lifecycle
from shellbox.backends.local.cgroup import delegated_cgroup_parent
from shellbox.backends.local.disk import LocalDiskPool, verified_local_disk_pool
from shellbox.backends.local.machine import LocalMachineFactory, check_local_environment
from shellbox.machine import (
    Command,
    CommandSemantics,
    ExitReason,
    MachineDiskFull,
    MachineSpec,
    MachineTerminated,
    UnsupportedMachineSpec,
)


@dataclass(frozen=True)
class ProbeRequirements:
    command_semantics: CommandSemantics = CommandSemantics.LINUX_PROCESS
    capabilities: tuple[str, ...] = ()
    docker_image: str | None = None


pytestmark = [pytest.mark.manual, pytest.mark.asyncio]

# XFS can fail a large write with a usable tail block remaining. Exhaust that
# tail in the guest before asserting a failed command at the actual limit.
# Keep diagnostics off quota-backed spools: closing a nonempty spool would free
# its blocks before the host observes the final quota state.
OVERFLOW_SCRIPT = (
    '/bin/dd if=/dev/zero of="$1" bs=1048576 count=128 2>/dev/null; '
    'while :; do /bin/dd if=/dev/zero bs=1 count=1024 >> "$1" 2>/dev/null || exit; done'
)

# The manual suite runs on a privileged Linux worker with a dedicated XFS
# prjquota test volume; XFS_PROJECT_QUOTA_VOLUME names its mount point.
XFS_PROJECT_QUOTA_VOLUME = Path(os.environ.get("XFS_PROJECT_QUOTA_VOLUME", "/mnt/xfs-quota-test"))


def _xfs_volume(tmp_path: Path) -> Path:
    if not XFS_PROJECT_QUOTA_VOLUME.is_dir():
        pytest.skip("Set XFS_PROJECT_QUOTA_VOLUME to an XFS prjquota mount for this suite")
    return XFS_PROJECT_QUOTA_VOLUME / tmp_path.name


@dataclass(frozen=True)
class DiskState:
    allocations: tuple[str, ...] = ()
    projects: tuple[int, ...] = ()


def disk_state(root: Path) -> DiskState:
    """Live allocations and the project IDs still stamped on them."""
    allocations = sorted(root.glob(f"{disk_lifecycle.ALLOCATION_PREFIX}*"))
    return DiskState(
        allocations=tuple(str(path) for path in allocations),
        projects=tuple(sorted(disk_lifecycle.project_attributes(path)[1] for path in allocations)),
    )


async def test_local_disk_verified_pool_is_shared_by_concurrent_host_requests(tmp_path):
    root = _xfs_volume(tmp_path) / "disks"
    first, second = await asyncio.gather(verified_local_disk_pool(root), verified_local_disk_pool(root))
    assert first is second
    assert disk_state(first.root) == DiskState()


async def test_local_disk_pool_rejects_non_prjquota_root(tmp_path):
    # tmp_path sits on the host's default filesystem (ext4/overlay/tmpfs),
    # which cannot host XFS project quotas; the pool must reject it.
    with pytest.raises(UnsupportedMachineSpec):
        LocalDiskPool(tmp_path / "disks")


async def test_local_disk_allocation_stamps_project_and_inheritance(tmp_path):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    disk = pool.create(64)
    try:
        # The quota charges only entries created below a stamped directory;
        # a guest write inherits the project through PROJINHERIT.
        assert disk_lifecycle.project_inherits(disk.directory)
        (disk.data / "guest-file").write_text("charged")
        assert disk_lifecycle.project_attributes(disk.data / "guest-file")[1] != 0
    finally:
        disk.close()
    assert disk_state(pool.root) == DiskState()


async def test_local_disk_image_cache_releases_cache_and_sandbox_allocations(tmp_path, executable_oci_image):
    cache_pool = LocalDiskPool(_xfs_volume(tmp_path) / "cache-disks")
    cache_disk = cache_pool.create(128)
    root = _xfs_volume(tmp_path) / "disks"
    try:
        factory = LocalMachineFactory(disk_root=root, image_cache=cache_disk.data / "images")
        machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
        try:
            assert (await machine.run(Command(("/bin/true",)))).exit_code == 0
        finally:
            await machine.close()
    finally:
        cache_disk.close()
    assert disk_state(root) == DiskState()
    assert disk_state(cache_pool.root) == DiskState()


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


@pytest.mark.parametrize("path", ["/app/fill", "/tmp/fill", "/dev/shm/fill", "/usr/fill"])
async def test_local_disk_overflow_returns_failure_and_neighbor_survives(tmp_path, executable_oci_image, path):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    spec = MachineSpec(executable_oci_image, workdir="/app", storage_mb=64)
    with pytest.raises(UnsupportedMachineSpec):
        check_local_environment(ProbeRequirements(), spec)
    factory.check_environment(ProbeRequirements(), spec)
    machine = await factory.create(spec)
    neighbor = await factory.create(replace(spec, storage_mb=96))
    try:
        assert (await machine.run(Command(("/bin/mkdir", "-p", str(Path(path).parent))))).exit_code == 0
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


@pytest.mark.parametrize("storage_mb", [64, 512])
async def test_local_disk_low_headroom_preserves_command_exit_status(tmp_path, executable_oci_image, storage_mb):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=storage_mb))
    allocation = storage_mb * 1024 * 1024
    try:
        await asyncio.to_thread(
            subprocess.run,
            ["fallocate", "-l", str(allocation - 2 * 1024 * 1024), str(machine.root / "app/fill")],
            check=True,
        )
        assert (await machine.run(Command(("/bin/sh", "-c", "exit 7"), output_limit_bytes=0))).exit_code == 7
        assert (await machine.run(Command(("/bin/true",)))).exit_code == 0
    finally:
        await machine.close()
    assert disk_state(root) == DiskState()


FILL_INODES = (
    "free=$(/bin/busybox stat -f -c %d /app); i=0; "
    'while [ "$i" -lt "$free" ]; do : > "/app/inode$i" || exit; i=$((i+1)); done; '
    'test "$(/bin/busybox stat -f -c %d /app)" = 0'
)


async def test_local_disk_full_inodes_block_spools_but_allow_recovery(tmp_path, executable_oci_image):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        session = await machine.open_process(Command(("/bin/sh", "-c", FILL_INODES)))
        try:
            assert await session.wait() == 0
        finally:
            await session.close()
        with pytest.raises(MachineDiskFull):
            await machine.run(Command(("/bin/true",)))
        recovery = await machine.open_process(Command(("/bin/sh", "-c", "rm /app/inode*")))
        try:
            assert await recovery.wait() == 0
        finally:
            await recovery.close()
        assert (await machine.run(Command(("/bin/true",)))).exit_code == 0
    finally:
        await machine.close()
    assert disk_state(root) == DiskState()


async def test_local_disk_stdin_exhaustion_preserves_error_and_allows_next_command(tmp_path, executable_oci_image):
    root = _xfs_volume(tmp_path) / "disks"
    factory = LocalMachineFactory(disk_root=root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        with pytest.raises(MachineDiskFull):
            await machine.run(Command(("/bin/cat",), stdin=bytes(96 * 1024 * 1024)))
        result = await machine.run(Command(("/bin/sh", "-c", "echo recovered")))
        assert (result.exit_code, result.stdout) == (0, b"recovered\n")
    finally:
        await machine.close()
    assert disk_state(root) == DiskState()


async def test_local_disk_failed_command_with_reclaimed_space_is_an_ordinary_failure(tmp_path, executable_oci_image):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    factory = LocalMachineFactory(disk_root=pool.root, image_cache=tmp_path / "images")
    machine = await factory.create(MachineSpec(executable_oci_image, workdir="/app", storage_mb=64))
    try:
        result = await machine.run(
            Command(
                (
                    "/bin/sh",
                    "-c",
                    "/bin/dd if=/dev/zero of=/app/fill bs=1048576 count=128 2>/dev/null; "
                    "/bin/busybox rm /app/fill; exit 7",
                ),
                output_limit_bytes=0,
            )
        )
        assert result.exit_code == 7
        assert (await machine.run(Command(("/bin/sh", "-c", "true")))).exit_code == 0
    finally:
        await machine.close()
    assert disk_state(pool.root) == DiskState()


async def test_local_disk_startup_reclaims_crashed_owner_and_keeps_live_neighbor(tmp_path):
    pool = LocalDiskPool(_xfs_volume(tmp_path) / "disks")
    crashed = pool.create(64)
    neighbor = pool.create(64)
    try:
        (neighbor.data / "answer").write_text("preserved")
        crashed.lease.close()  # The owner died; the kernel released its flock.
        LocalDiskPool(pool.root)
        assert not crashed.directory.exists()
        assert (neighbor.data / "answer").read_text() == "preserved"
    finally:
        neighbor.close()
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


async def test_local_disk_owner_crash_triggers_pool_reclaim(tmp_path):
    root = _xfs_volume(tmp_path) / "disks"
    program = (
        "import os\nfrom pathlib import Path\n"
        "from shellbox.backends.local.disk import LocalDiskPool\n"
        f"disk=LocalDiskPool(Path({str(root)!r})).create(64)\n"
        "print(disk.directory, flush=True)\nos._exit(0)\n"
    )
    process = await asyncio.create_subprocess_exec(sys.executable, "-c", program, stdout=asyncio.subprocess.PIPE)
    stdout, _ = await process.communicate()
    assert process.returncode == 0
    assert Path(stdout.decode().strip()).exists()
    LocalDiskPool(root)
    assert disk_state(root) == DiskState()
