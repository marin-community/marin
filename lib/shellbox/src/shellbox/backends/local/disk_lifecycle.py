# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""XFS project-quota lifecycle helpers for privileged LOCAL workers.

A project quota charges every file below a sandbox directory to one project
ID: ``xfs_quota project -s`` stamps the directory's ID and PROJINHERIT, new
entries inherit both, and ``limit -p bhard=`` caps the project's total bytes.
No filesystem image, loop device or guardian process exists; reclaiming an
allocation is unmounting its OverlayFS root (when one was mounted), clearing
the project binding, and removing the directory — all under the lease flock
the kernel already releases when its holder dies.
"""


import fcntl
import os
import shlex
import shutil
import struct
import subprocess
import time
from pathlib import Path

ALLOCATION_PREFIX = "sandbox-"
POOL_LOCK_FILE = "pool.lock"
LEASE_FILE = "lease"
DATA_DIRECTORY = "data"
ROOT_DIRECTORY = "root"
SHARED_MEMORY_DIRECTORY = "shm"
STICKY_WORLD_WRITABLE = 0o1777
MEBIBYTE = 1024 * 1024
COMMAND_TIMEOUT = 30
CLEANUP_TIMEOUT = 30
# The image cache holds shared read-only lower layers; guests must never be
# charged for them, so it stays outside every sandbox's project.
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


def filesystem_properties(path: Path) -> tuple[str, str]:
    """Return the filesystem type and option list of the mount containing ``path``."""
    output = run("findmnt", "--noheadings", "--output", "FSTYPE,OPTIONS", "--target", str(path))
    fields = output.split(maxsplit=1)
    return fields[0], fields[1] if len(fields) > 1 else ""


def mount_point(path: Path) -> Path:
    """Return the mount point of the filesystem containing ``path``."""
    return Path(run("findmnt", "--noheadings", "--output", "TARGET", "--target", str(path)))


def project_attributes(path: Path) -> tuple[int, int]:
    """Return the fsxattr flags and project ID of ``path`` (FS_IOC_FSGETXATTR)."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        xflags, _, _, project, _ = FSXATTR.unpack(fcntl.ioctl(descriptor, FS_IOC_FSGETXATTR, bytes(FSXATTR.size)))
    finally:
        os.close(descriptor)
    return xflags, project


def project_inherits(path: Path) -> bool:
    """Whether ``path`` carries a project ID and PROJINHERIT."""
    xflags, project = project_attributes(path)
    return project != 0 and bool(xflags & FS_XFLAG_PROJINHERIT)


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


def quota_state(mount: Path) -> None:
    """Fail unless XFS project quota accounting and enforcement are both on."""
    state = run("xfs_quota", "-x", "-c", "state -p", str(mount))
    for required in ("Accounting: ON", "Enforcement: ON"):
        if required not in state:
            raise RuntimeError(f"XFS project quota is not enforced on {mount}: {required} missing")


def reclaim(directory: Path) -> None:
    """Remove one allocation: unmount its OverlayFS root, then its files.

    ``directory/root`` holds a host OverlayFS mount for OCI guests. It is
    unmounted with retries because bwrap's namespace teardown can race the
    machine close; the retry never outlives ``CLEANUP_TIMEOUT``.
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
    shutil.rmtree(directory)
