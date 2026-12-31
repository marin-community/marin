# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""XFS project-quota lifecycle helpers for privileged LOCAL workers.

A project quota charges every file below a sandbox directory to one project
ID: ``xfs_quota project -s`` stamps the directory's ID and PROJINHERIT, new
entries inherit both, and ``limit -p bhard=`` caps the project's total bytes.
Reclaiming an allocation unmounts its OverlayFS root when a guest had one,
clears the project binding, and removes the directory, all under the lease
flock the kernel already releases when its holder dies.

Project IDs and their limits belong to the whole XFS filesystem, so the claims
live in one registry directory at the filesystem's mount point, which every
LOCAL pool on that filesystem shares. Independent pools on one mount therefore
draw from one set of IDs, however many roots or worker processes they use.
"""

import errno
import fcntl
import os
import shlex
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from shellbox.machine import UnsupportedMachineSpec

ALLOCATION_PREFIX = "sandbox-"
LEASE_FILE = "lease"
DATA_DIRECTORY = "data"
ROOT_DIRECTORY = "root"
SHARED_MEMORY_DIRECTORY = "shm"
STICKY_WORLD_WRITABLE = 0o1777
MEBIBYTE = 1024 * 1024
COMMAND_TIMEOUT = 30
CLEANUP_TIMEOUT = 30
STORAGE_EXHAUSTED_ERRNOS = (errno.ENOSPC, errno.EDQUOT)
"""The errnos a full project quota reports for an allocation or a write."""
PROJECT_REGISTRY_DIRECTORY = ".shellbox-projects"
"""The per-filesystem project-ID claims, at the root of the filesystem's mount."""
REGISTRY_LOCK_FILE = "pool.lock"
ALLOCATION_FILE = "allocation"
PROJECT_ID_MIN = 1 << 31
"""The pool allocates from the upper half of the uint32 ID range, so its IDs
cannot collide with the low IDs /etc/projid names, or with project 0, on which
limits are not enforced."""
PROJECT_ID_MAX = 1 << 32
# include/uapi/linux/fs.h: struct fsxattr is five uint32 fields plus eight
# bytes of padding, so FS_IOC_FSGETXATTR reads 28 bytes and fsx_projid is the
# fourth uint32.
FSXATTR = struct.Struct("=5I")
FS_IOC_FSGETXATTR = 0x801C581F
FS_XFLAG_PROJINHERIT = 0x200


def run(*argv: str) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=COMMAND_TIMEOUT)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


@dataclass(frozen=True)
class ProjectAttributes:
    """The XFS project attributes of one file or directory."""

    xflags: int
    project: int


def filesystem_properties(path: Path) -> tuple[str, str]:
    """Return the filesystem type and option list of the mount containing ``path``."""
    output = run("findmnt", "--noheadings", "--output", "FSTYPE,OPTIONS", "--target", str(path))
    fields = output.split(maxsplit=1)
    return fields[0], fields[1] if len(fields) > 1 else ""


def mount_point(path: Path) -> Path:
    """Return the mount point of the filesystem containing ``path``."""
    return Path(run("findmnt", "--noheadings", "--output", "TARGET", "--target", str(path)))


def project_attributes(path: Path) -> ProjectAttributes:
    """Return the fsxattr flags and project ID of ``path`` (FS_IOC_FSGETXATTR)."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        xflags, _, _, project, _ = FSXATTR.unpack(fcntl.ioctl(descriptor, FS_IOC_FSGETXATTR, bytes(FSXATTR.size)))
    finally:
        os.close(descriptor)
    return ProjectAttributes(xflags, project)


def set_project(mount: Path, directory: Path, project: int) -> None:
    """Stamp ``directory`` with ``project`` and PROJINHERIT, so new entries inherit both.

    Must run before any sandbox subdirectory exists: PROJINHERIT only reaches
    entries created after it is set.
    """
    run("xfs_quota", "-x", "-c", f"project -s -p {shlex.quote(str(directory))} {project}", str(mount))


def project_clear(mount: Path, directory: Path, project: int) -> None:
    """Remove ``directory``'s project binding; other allocations are untouched."""
    run("xfs_quota", "-x", "-c", f"project -C -p {shlex.quote(str(directory))} {project}", str(mount))


def set_project_limit(mount: Path, project: int, *, storage_mb: int) -> None:
    """Set the project's hard byte limit; ``bsoft`` stays unset.

    ``bhard`` uses mkfs.xfs byte suffixes, so ``{n}m`` is exactly ``n`` MiB
    regardless of the filesystem's block size. A hard inode limit of one per
    4 KiB bounds metadata abuse while leaving every byte usable for data.
    """
    run(
        "xfs_quota",
        "-x",
        "-c",
        f"limit -p bhard={storage_mb}m ihard={storage_mb * MEBIBYTE // 4096} {project}",
        str(mount),
    )


def clear_project_limit(mount: Path, project: int) -> None:
    """Remove the project's limits so its ID can be reused by another sandbox."""
    run("xfs_quota", "-x", "-c", f"limit -p bhard=0 ihard=0 {project}", str(mount))


def require_project_quota(mount: Path) -> None:
    """Fail unless XFS project quota accounting and enforcement are both on."""
    state = run("xfs_quota", "-x", "-c", "state -p", str(mount))
    for required in ("Accounting: ON", "Enforcement: ON"):
        if required not in state:
            raise RuntimeError(f"XFS project quota is not enforced on {mount}: {required} missing")


def recorded_project_ids(mount: Path) -> set[int]:
    """The project IDs that already have quota records on the filesystem.

    Limits belong to the filesystem, not to one pool's root, so a pool must
    treat every recorded ID as taken even when it has no claim directory of its
    own, such as one left by an interrupted older pool or another tool.
    """
    report = run("xfs_quota", "-x", "-c", "report -p -N -n", str(mount))
    return {
        int(fields[0].removeprefix("#"))
        for line in report.splitlines()
        if (fields := line.split()) and fields[0].removeprefix("#").isdecimal()
    }


@dataclass(frozen=True)
class ProjectRegistry:
    """The project-ID claims one XFS filesystem shares with every pool on it."""

    mount: Path
    directory: Path

    def claim_path(self, project: int) -> Path:
        return self.directory / str(project)


def open_project_registry(mount: Path) -> ProjectRegistry:
    """Open the filesystem's shared claim directory, creating it when absent."""
    directory = mount / PROJECT_REGISTRY_DIRECTORY
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
    except OSError as error:
        raise UnsupportedMachineSpec(f"LOCAL disk enforcement cannot create {directory}: {error}") from error
    attributes = directory.stat()
    if attributes.st_uid != 0 or attributes.st_mode & 0o077:
        raise UnsupportedMachineSpec(f"LOCAL project registry {directory} must be root-owned with mode 0700")
    return ProjectRegistry(mount, directory)


@contextmanager
def project_registry_lock(registry: ProjectRegistry) -> Iterator[None]:
    """Serialize project-ID allocation and reclamation for the whole filesystem."""
    with (registry.directory / REGISTRY_LOCK_FILE).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def claimed_allocations(registry: ProjectRegistry) -> dict[int, Path]:
    """The allocation each claimed project ID belongs to, from the registry."""
    allocations = {}
    for claim in registry.directory.iterdir():
        if not claim.name.isdecimal():
            continue
        try:
            allocation = (claim / ALLOCATION_FILE).read_text().strip()
        except FileNotFoundError:
            continue  # A concurrent release removed the claim.
        allocations[int(claim.name)] = Path(allocation)
    return allocations


def claim_project(registry: ProjectRegistry, allocation: Path) -> int:
    """Reserve one unused project ID on the filesystem for ``allocation``.

    The claim directory is published by renaming a complete one, which fails
    when the ID is taken, so pools in other processes and other roots on the
    same filesystem cannot be issued the same ID.
    """
    taken = recorded_project_ids(registry.mount) | set(claimed_allocations(registry))
    for candidate in range(PROJECT_ID_MIN, PROJECT_ID_MAX):
        if candidate in taken:
            continue
        staging = Path(tempfile.mkdtemp(prefix=".claim-", dir=registry.directory))
        try:
            (staging / ALLOCATION_FILE).write_text(str(allocation))
            os.rename(staging, registry.claim_path(candidate))
        except OSError as error:
            shutil.rmtree(staging, ignore_errors=True)
            if error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                continue  # Another pool claimed this ID first.
            raise
        return candidate
    raise RuntimeError(f"No free XFS project ID remains on {registry.mount}")


def release_project(registry: ProjectRegistry, project: int) -> None:
    """Drop the project's limits and claim, so another sandbox may use the ID."""
    clear_project_limit(registry.mount, project)
    claim = registry.claim_path(project)
    if claim.exists():
        shutil.rmtree(claim)


def reclaim(directory: Path) -> None:
    """Remove one allocation: unmount its OverlayFS root, then its files.

    ``directory/root`` holds a host OverlayFS mount for OCI guests. It is
    unmounted with retries because bwrap's namespace teardown can race the
    machine close. Each attempt is bounded by ``COMMAND_TIMEOUT`` and the retries
    stop once ``CLEANUP_TIMEOUT`` has elapsed.
    """
    root = directory / ROOT_DIRECTORY
    deadline = time.monotonic() + CLEANUP_TIMEOUT
    while os.path.ismount(root):
        result = subprocess.run(["umount", str(root)], capture_output=True, text=True, timeout=COMMAND_TIMEOUT)
        if result.returncode == 0:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Cannot reclaim local disk mount {root}: {result.stderr.strip()}")
        # bwrap's parent-death signal and the kernel's final namespace release
        # can race the control pipe closing after owner death.
        time.sleep(0.05)
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass  # Another pool's reclaim won the race.
