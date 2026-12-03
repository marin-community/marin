# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verified XFS project quotas for privileged LOCAL workers."""

import asyncio
import errno
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from _thread import LockType
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

from shellbox.backends.local import disk_lifecycle
from shellbox.machine import MachineDiskFull, UnsupportedMachineSpec

PROBE_STORAGE_MB = 64
POOL_CACHE_SIZE = 16
POOL_CACHE_LOCK = threading.Lock()
# XFS project IDs are uint32. The pool allocates from the upper half so its
# IDs cannot collide with the low IDs /etc/projid names on any distribution,
# and never with project 0, on which limits are not enforced.
PROJECT_ID_MIN = 1 << 31


@dataclass(frozen=True)
class PoolIdentity:
    pid: int
    mount_namespace: int
    root: Path
    device: int
    inode: int


@dataclass
class _PoolEntry:
    identity: PoolIdentity
    lock: LockType = field(default_factory=threading.Lock)
    pool: "LocalDiskPool | None" = None


async def verified_local_disk_pool(root: Path) -> "LocalDiskPool":
    """Reuse one verified pool per worker process, mount namespace and disk root."""
    return await asyncio.to_thread(_verified_local_disk_pool, root)


def _verified_local_disk_pool(root: Path) -> "LocalDiskPool":
    try:
        mount_namespace = os.stat("/proc/self/ns/mnt").st_ino
    except FileNotFoundError as error:
        raise UnsupportedMachineSpec("LOCAL disk enforcement requires a privileged Linux mount namespace") from error
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = root.stat()
    key = PoolIdentity(os.getpid(), mount_namespace, root, identity.st_dev, identity.st_ino)
    with POOL_CACHE_LOCK:
        entry = _pool_entry(key)
    with entry.lock:
        if entry.pool is None:
            entry.pool = LocalDiskPool(entry.identity.root)
        return entry.pool


@lru_cache(maxsize=POOL_CACHE_SIZE)
def _pool_entry(key: PoolIdentity) -> _PoolEntry:
    return _PoolEntry(key)


@dataclass
class LocalDisk:
    """A bounded directory tree whose project quota charges every guest write."""

    directory: Path
    pool: "LocalDiskPool"
    lease: BinaryIO

    @property
    def data(self) -> Path:
        return self.directory / disk_lifecycle.DATA_DIRECTORY

    def overlay(self, lower: Path) -> Path:
        """Mount a writable root with all copy-up and metadata charged to this disk."""
        if any(character in str(lower) for character in (",", ":", "\n", "\\")):
            raise UnsupportedMachineSpec("LOCAL image cache cannot contain OverlayFS option separators")
        upper, work = self.data / "upper", self.data / "work"
        upper.mkdir()
        work.mkdir()
        root = self.directory / disk_lifecycle.ROOT_DIRECTORY
        # upper and work inherit the sandbox project through PROJINHERIT, so
        # every copy-up write is charged even though overlayfs creates files itself.
        disk_lifecycle.run(
            "mount",
            "-t",
            "overlay",
            "overlay",
            "-o",
            f"lowerdir={lower},upperdir={upper},workdir={work},nodev,nosuid",
            str(root),
        )
        return root

    @contextmanager
    def spool(self) -> Iterator[BinaryIO]:
        """Allocate a command spool; raise MachineDiskFull when its setup exhausts storage."""
        with ExitStack() as resources:
            try:
                output = resources.enter_context(tempfile.TemporaryFile(dir=self.data, buffering=0))
            except OSError as error:
                if error.errno in (errno.ENOSPC, errno.EDQUOT):
                    raise MachineDiskFull("LOCAL cannot allocate a command spool") from error
                raise
            yield output

    def close(self) -> None:
        """Release the allocation; the pool reclaims its directory and project ID."""
        self.pool._release(self)


def _validated_root(root: Path) -> tuple[Path, Path]:
    """Return the validated root and its XFS mount point."""
    if sys.platform != "linux" or os.geteuid() != 0:
        raise UnsupportedMachineSpec("LOCAL disk enforcement requires a privileged Linux worker")
    for program in ("xfs_quota", "mount", "umount", "findmnt"):
        if shutil.which(program) is None:
            raise UnsupportedMachineSpec(f"LOCAL disk enforcement requires host executable {program}")
    root = root.resolve()
    if any(character in str(root) for character in (",", ":", "\n", "\\")):
        raise UnsupportedMachineSpec("LOCAL disk root cannot contain OverlayFS option separators")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != 0 or root.stat().st_mode & 0o077:
        raise UnsupportedMachineSpec("LOCAL disk root must be root-owned and mode 0700")
    propagation = disk_lifecycle.run("findmnt", "--noheadings", "--output", "PROPAGATION", "--target", str(root))
    if "shared" in propagation:
        raise UnsupportedMachineSpec("LOCAL disk root must be in a private/slave pod mount namespace")
    filesystem, options = disk_lifecycle.filesystem_properties(root)
    if filesystem != "xfs" or not ({"prjquota", "pquota"} & set(options.split(","))):
        raise UnsupportedMachineSpec("LOCAL disk enforcement requires an XFS filesystem mounted with prjquota")
    return root, disk_lifecycle.mount_point(root)


class LocalDiskPool:
    """A host capability: construction verifies quota enforcement and cleanup.

    Use a directory on the worker's XFS prjquota filesystem, shared by its
    LOCAL factories. Allocations with released leases are reclaimed at
    construction and before each allocation; project IDs are read back from
    the filesystem, so a stale allocation is never skipped by the ID scan.
    """

    def __init__(self, root: Path):
        self.root, self.mount = _validated_root(root)
        with _pool_lock(self.root):
            self._reclaim()
        self._verify_quota()

    def _reclaim(self) -> None:
        for directory in self.root.glob(f"{disk_lifecycle.ALLOCATION_PREFIX}*"):
            try:
                lease_file = (directory / disk_lifecycle.LEASE_FILE).open("a")
            except FileNotFoundError:
                continue  # A live allocation finished removing its directory.
            with lease_file as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_NB | fcntl.LOCK_EX)
                except BlockingIOError:
                    continue
                if directory.exists():
                    self._reclaim_directory(directory)

    def _reclaim_directory(self, directory: Path) -> None:
        """Clear one allocation's quota binding and remove its files, keeping the ID reusable."""
        project = self._directory_project(directory)
        if project:
            disk_lifecycle.clear_project_limit(self.mount, project)
            disk_lifecycle.project_clear(self.mount, directory, project)
        disk_lifecycle.reclaim(directory)

    def _verify_quota(self) -> None:
        try:
            self._probe()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            raise UnsupportedMachineSpec(f"LOCAL disk enforcement host probe failed: {error}") from error

    def create(self, storage_mb: int) -> LocalDisk:
        """Create a sandbox directory whose project hard limit is ``storage_mb`` MiB."""
        with _pool_lock(self.root):
            self._reclaim()
            directory = Path(tempfile.mkdtemp(prefix=disk_lifecycle.ALLOCATION_PREFIX, dir=self.root))
            lease = (directory / disk_lifecycle.LEASE_FILE).open("a")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX)
                # Stamp the directory before creating anything inside it, so
                # every entry inherits the project through PROJINHERIT.
                project = self._allocate_project()
                disk_lifecycle.set_project(self.mount, directory, project)
                data = directory / disk_lifecycle.DATA_DIRECTORY
                data.mkdir()
                (directory / disk_lifecycle.ROOT_DIRECTORY).mkdir()
                disk_lifecycle.set_project_limit(self.mount, project, storage_mb=storage_mb)
                shared = data / disk_lifecycle.SHARED_MEMORY_DIRECTORY
                shared.mkdir(mode=disk_lifecycle.STICKY_WORLD_WRITABLE)
                shared.chmod(disk_lifecycle.STICKY_WORLD_WRITABLE)
            except BaseException:
                self._reclaim_directory(directory)
                lease.close()
                raise
        return LocalDisk(directory, self, lease)

    def _allocate_project(self) -> int:
        """Pick an unused project ID from the pool's range, by live allocation."""
        taken = self._live_projects()
        for candidate in range(PROJECT_ID_MIN, 1 << 32):
            if candidate not in taken:
                return candidate
        raise RuntimeError("No free XFS project ID remains in the pool's range")

    def _live_projects(self) -> set[int]:
        """Project IDs stamped on live allocations, from the filesystem itself."""
        return {
            project
            for project in (
                self._directory_project(directory)
                for directory in self.root.glob(f"{disk_lifecycle.ALLOCATION_PREFIX}*")
            )
            if project
        }

    def _directory_project(self, directory: Path) -> int:
        """The project ID stamped on one allocation directory, or 0 when absent.

        A missing directory is the one absence signal: the allocation was
        never finished or is already being removed. Any other failure —
        permissions, I/O — must stop the pool rather than risk reissuing a
        live allocation's project ID.
        """
        try:
            return disk_lifecycle.project_attributes(directory)[1]
        except FileNotFoundError:
            return 0

    def _release(self, disk: LocalDisk) -> None:
        """Synchronously reclaim one allocation after releasing its lease."""
        with _pool_lock(self.root):
            disk.lease.close()
            if disk.directory.exists():
                self._reclaim_directory(disk.directory)

    def _probe(self) -> None:
        disk_lifecycle.require_project_quota(self.mount)
        disk = self.create(PROBE_STORAGE_MB)
        try:
            lower = disk.directory / "lower"
            lower.mkdir()
            (lower / "image-file").write_text("read-only base")
            root = disk.overlay(lower)
            assert (root / "image-file").read_text() == "read-only base"
            with (root / "overflow").open("wb", buffering=0) as output:
                try:
                    for _ in range(PROBE_STORAGE_MB + 1):
                        output.write(bytes(disk_lifecycle.MEBIBYTE))
                except OSError as error:
                    if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                        raise
                else:
                    raise RuntimeError("XFS project quota did not return EDQUOT/ENOSPC")
        finally:
            disk.close()


@contextmanager
def _pool_lock(root: Path) -> Iterator[None]:
    with (root / disk_lifecycle.POOL_LOCK_FILE).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
