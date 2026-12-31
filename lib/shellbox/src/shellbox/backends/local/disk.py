# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verified XFS project quotas for privileged LOCAL workers."""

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
OVERLAY_OPTION_SEPARATORS = (",", ":", "\n", "\\")
"""Characters that would end an OverlayFS ``lowerdir`` option early."""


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


def verified_local_disk_pool(root: Path) -> "LocalDiskPool":
    """Return the verified pool for ``root``, shared by worker process, mount namespace and root.

    Sharing only avoids repeating the probe: a cache miss builds an equivalent
    pool, and the filesystem's registry and each allocation's lease still decide
    project IDs and reclamation.
    """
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
    project: int
    released: bool = False

    @property
    def data(self) -> Path:
        return self.directory / disk_lifecycle.DATA_DIRECTORY

    def overlay(self, lower: Path) -> Path:
        """Mount a writable root with all copy-up and metadata charged to this disk."""
        _require_overlay_safe_path(lower, "LOCAL image cache")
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
                if error.errno in disk_lifecycle.STORAGE_EXHAUSTED_ERRNOS:
                    raise MachineDiskFull("LOCAL cannot allocate a command spool") from error
                raise
            yield output

    def close(self) -> None:
        """Release the allocation; the pool reclaims its directory and project ID."""
        self.pool.release(self)


def _require_overlay_safe_path(path: Path, subject: str) -> None:
    """Refuse a path whose characters would break an OverlayFS or project-quota option list."""
    if any(character in str(path) for character in OVERLAY_OPTION_SEPARATORS):
        raise UnsupportedMachineSpec(f"{subject} cannot contain OverlayFS option separators")


def _validated_root(root: Path) -> tuple[Path, Path]:
    """Return the validated root and its XFS mount point."""
    if sys.platform != "linux" or os.geteuid() != 0:
        raise UnsupportedMachineSpec("LOCAL disk enforcement requires a privileged Linux worker")
    for program in ("xfs_quota", "mount", "umount", "findmnt"):
        if shutil.which(program) is None:
            raise UnsupportedMachineSpec(f"LOCAL disk enforcement requires host executable {program}")
    root = root.resolve()
    _require_overlay_safe_path(root, "LOCAL disk root")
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

    Use a directory on the worker's XFS prjquota filesystem. Every pool on one
    filesystem shares its project-ID registry at the mount point, so two pools
    with independent roots never allocate the same ID or clear each other's
    limits. Allocations with released leases are reclaimed at construction and
    before each allocation.
    """

    def __init__(self, root: Path):
        self.root, self.mount = _validated_root(root)
        self.registry = disk_lifecycle.open_project_registry(self.mount)
        with disk_lifecycle.project_registry_lock(self.registry):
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
                try:
                    project = disk_lifecycle.project_attributes(directory).project
                except FileNotFoundError:
                    continue  # A concurrent reclaim already removed it.
                if directory.exists():
                    self._reclaim_directory(directory, project)
        # A claim whose allocation is already gone holds no space; release its
        # ID for reuse. Claims on other roots' live allocations stay untouched.
        for project, allocation in disk_lifecycle.claimed_allocations(self.registry).items():
            if not allocation.exists():
                disk_lifecycle.release_project(self.registry, project)

    def _reclaim_directory(self, directory: Path, project: int) -> None:
        """Clear one allocation's quota binding and remove its files, keeping the ID reusable."""
        if project:
            disk_lifecycle.release_project(self.registry, project)
            disk_lifecycle.project_clear(self.mount, directory, project)
        disk_lifecycle.reclaim(directory)

    def _verify_quota(self) -> None:
        try:
            self._probe()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            raise UnsupportedMachineSpec(f"LOCAL disk enforcement host probe failed: {error}") from error

    def create(self, storage_mb: int) -> LocalDisk:
        """Create a sandbox directory whose project hard limit is ``storage_mb`` MiB."""
        with disk_lifecycle.project_registry_lock(self.registry):
            self._reclaim()
            return self._allocate(storage_mb)

    def _allocate(self, storage_mb: int) -> LocalDisk:
        directory = Path(tempfile.mkdtemp(prefix=disk_lifecycle.ALLOCATION_PREFIX, dir=self.root))
        lease = (directory / disk_lifecycle.LEASE_FILE).open("a")
        fcntl.flock(lease, fcntl.LOCK_EX)
        project = 0
        try:
            # Claim before stamping, and stamp before creating anything inside
            # the directory: PROJINHERIT only charges entries created after it.
            project = disk_lifecycle.claim_project(self.registry, directory)
            disk_lifecycle.set_project(self.mount, directory, project)
            (directory / disk_lifecycle.DATA_DIRECTORY).mkdir()
            (directory / disk_lifecycle.ROOT_DIRECTORY).mkdir()
            shared = directory / disk_lifecycle.DATA_DIRECTORY / disk_lifecycle.SHARED_MEMORY_DIRECTORY
            shared.mkdir(mode=disk_lifecycle.STICKY_WORLD_WRITABLE)
            shared.chmod(disk_lifecycle.STICKY_WORLD_WRITABLE)
            disk_lifecycle.set_project_limit(self.mount, project, storage_mb=storage_mb)
        except BaseException:
            self._reclaim_directory(directory, project)
            lease.close()
            raise
        return LocalDisk(directory, self, lease, project)

    def release(self, disk: LocalDisk) -> None:
        """Synchronously reclaim one allocation after releasing its lease."""
        with disk_lifecycle.project_registry_lock(self.registry):
            if disk.released:
                return
            disk.released = True
            disk.lease.close()
            if disk.directory.exists():
                self._reclaim_directory(disk.directory, disk.project)
            else:
                disk_lifecycle.release_project(self.registry, disk.project)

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
                    if error.errno not in disk_lifecycle.STORAGE_EXHAUSTED_ERRNOS:
                        raise
                else:
                    raise RuntimeError("XFS project quota did not return EDQUOT/ENOSPC")
        finally:
            disk.close()
