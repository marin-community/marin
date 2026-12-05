# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine resource limits and command containment in a delegated cgroup v2 tree."""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from uuid import uuid4

from shellbox.machine import UnsupportedMachineSpec
from shellbox.process_session import await_cleanup, own_cleanup

CGROUP_ROOT = Path("/sys/fs/cgroup")
CGROUP_KILL_FILE = "cgroup.kill"
CPU_MAX_FILE = "cpu.max"
MEMORY_MAX_FILE = "memory.max"
MEMORY_SWAP_MAX_FILE = "memory.swap.max"
MEMORY_OOM_GROUP_FILE = "memory.oom.group"
CPU_PERIOD = 100000
CLOSE_TIMEOUT = 10
UNIT_SUFFIXES = (".service", ".scope")
WORKER_LEAF_NAME = "worker"
logger = logging.getLogger(__name__)


def _current_cgroup() -> Path:
    membership = next(line for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    return (CGROUP_ROOT / membership.removeprefix("0::").lstrip("/")).resolve()


def memory_limit_bytes() -> int:
    """Read the effective finite memory limit of this process's cgroup hierarchy."""
    try:
        current = _current_cgroup()
    except (OSError, StopIteration) as error:
        raise UnsupportedMachineSpec("Cannot resolve the process's cgroup memory limit") from error
    if not current.is_relative_to(CGROUP_ROOT):
        raise UnsupportedMachineSpec("The process's cgroup is outside its mounted hierarchy")
    limits = []
    for path in (current, *current.parents):
        if not path.is_relative_to(CGROUP_ROOT):
            break
        try:
            value = (path / MEMORY_MAX_FILE).read_text().strip()
        except FileNotFoundError:
            continue
        if value == "max":
            continue
        limit = int(value)
        if limit <= 0:
            raise UnsupportedMachineSpec(f"Invalid cgroup memory limit at {path}")
        limits.append(limit)
    if not limits:
        raise UnsupportedMachineSpec("Local admission requires a finite cgroup memory limit")
    return min(limits)


def check_cgroup_parent(parent: Path) -> None:
    """Require a writable delegated hierarchy with recursive process cleanup."""
    if not (CGROUP_ROOT / "cgroup.controllers").is_file() or not parent.is_dir():
        raise UnsupportedMachineSpec("Local process containment requires a delegated cgroup v2 directory")
    if parent.stat().st_dev != CGROUP_ROOT.stat().st_dev:
        raise UnsupportedMachineSpec("The delegated parent must be on the cgroup v2 filesystem")
    if not os.access(parent / CGROUP_KILL_FILE, os.W_OK):
        raise UnsupportedMachineSpec("Local cgroup cleanup requires writable kernel cgroup.kill support")
    current = _current_cgroup()
    if not current.is_relative_to(CGROUP_ROOT):
        raise UnsupportedMachineSpec("The worker's cgroup is outside its mounted cgroup hierarchy")
    common = Path(os.path.commonpath((parent, current)))
    if not all(os.access(path, os.W_OK) for path in (parent, common / "cgroup.procs")):
        raise UnsupportedMachineSpec("Run the local worker inside a writable delegated cgroup hierarchy")


def cgroup_limits_applied(path: Path, *, cpus: int, memory_mb: int) -> bool:
    """Whether the kernel actually applied the demanded limits to a machine cgroup."""
    try:
        quota, period = (path / CPU_MAX_FILE).read_text().split()[:2]
        cpu_applied = int(quota) == cpus * CPU_PERIOD and int(period) == CPU_PERIOD
        memory_applied = int((path / MEMORY_MAX_FILE).read_text()) == memory_mb * 1024 * 1024
        return cpu_applied and memory_applied
    except (OSError, ValueError) as error:
        logger.warning("Cannot read back limits in %s: %s", path, error)
        return False


def probe_cgroup_limits(parent: Path, *, cpus: int = 1, memory_mb: int = 1024) -> bool:
    """Create a throwaway machine cgroup and verify the kernel applied its limits.

    Container scopes cannot enable domain controllers while the worker's own
    process stays inside them (cgroup v2's no-internal-process rule), and some
    runtimes also refuse the memory controller outright. Readback catches
    limit writes that only logged a warning.
    """
    try:
        cgroup = LocalCgroupPool(parent, max_idle=0).acquire(cpus=cpus, memory_mb=memory_mb)
    except (OSError, UnsupportedMachineSpec) as error:
        logger.warning("Cannot probe cgroup limits under %s: %s", parent, error)
        return False
    try:
        return cgroup_limits_applied(cgroup.path, cpus=cpus, memory_mb=memory_mb)
    finally:
        cgroup.close_if_empty()


def _delegation_target(current: Path) -> tuple[Path, Path | None]:
    """Return the delegation parent and the leaf group to move this worker into.

    The parent never lies above the worker's own unit, so sandbox groups stay
    inside the worker's container scope. An empty enclosing unit (the systemd
    ``DelegateSubgroup`` layout) or an existing worker leaf needs no move.
    Otherwise the unit directly contains the worker — for example a container
    scope — and its processes must move into a child leaf before the unit can
    enable domain controllers for children (cgroup v2's no-internal-process
    rule).
    """
    unit = current.parent
    if unit != current and unit.is_relative_to(CGROUP_ROOT):
        if current.name == WORKER_LEAF_NAME or (
            unit.name.endswith(UNIT_SUFFIXES) and not (unit / "cgroup.procs").read_text().strip()
        ):
            return unit, None
    return current, current / WORKER_LEAF_NAME


def _move_worker_processes(current: Path, leaf: Path) -> None:
    """Move every process listed in ``current`` into the child ``leaf`` group.

    Processes that disappear or refuse to migrate only warn: discovery still
    returns the parent for containment, and the limits probe reports whether
    the kernel can enforce limits afterwards.
    """
    try:
        leaf.mkdir(exist_ok=True)
        for pid in (current / "cgroup.procs").read_text().split():
            try:
                (leaf / "cgroup.procs").write_text(pid)
            except OSError as error:
                logger.warning("Cannot move process %s into %s: %s", pid, leaf, error)
    except OSError as error:
        logger.warning("Cannot create the worker leaf group %s: %s", leaf, error)


def delegated_cgroup_parent() -> Path | None:
    """Find a writable delegation inside the worker's own scope to enforce limits in.

    The parent is the worker's enclosing unit: the empty unit above a
    ``DelegateSubgroup`` subgroup, or the worker's own scope after its
    processes move into a child leaf group. Sandbox groups become siblings of
    that leaf, always inside the worker's container scope — never a pod slice
    or other parent above it. If the parent cannot apply CPU and memory
    limits, it is still returned for process containment and unavailable
    limits warn at use.
    """
    if not (CGROUP_ROOT / "cgroup.controllers").is_file():
        return None
    current = _current_cgroup()
    if not current.is_relative_to(CGROUP_ROOT):
        return None
    parent, leaf = _delegation_target(current)
    try:
        check_cgroup_parent(parent)
    except UnsupportedMachineSpec:
        return None
    if leaf is not None:
        _move_worker_processes(current, leaf)
    if probe_cgroup_limits(parent):
        return parent
    logger.warning("Cgroup delegation %s cannot enforce cpu/memory limits; using it for containment only", parent)
    return parent


def _apply_resource_limits(parent: Path, path: Path, *, cpus: int | None, memory_mb: int | None) -> None:
    for controller, value in (("cpu", cpus), ("memory", memory_mb)):
        if value is None:
            continue
        try:
            enabled = (parent / "cgroup.subtree_control").read_text().split()
            if controller not in enabled:
                (parent / "cgroup.subtree_control").write_text(f"+{controller}")
            if controller == "cpu":
                (path / CPU_MAX_FILE).write_text(f"{value * CPU_PERIOD} {CPU_PERIOD}")
            else:
                (path / MEMORY_MAX_FILE).write_text(str(value * 1024 * 1024))
                (path / MEMORY_SWAP_MAX_FILE).write_text("0")
                (path / MEMORY_OOM_GROUP_FILE).write_text("1")
        except OSError as error:
            logger.warning("Cannot apply local %s limit %s in %s: %s", controller, value, path, error)


@dataclass(eq=False)
class MachineCgroup:
    path: Path
    _pool: "LocalCgroupPool | None" = field(default=None, repr=False)
    _closing: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def create_child(self) -> "MachineCgroup":
        """Create a leaf inheriting the machine's aggregate limits."""
        if self._closed or self._closing is not None:
            raise RuntimeError("Cannot create a child in a closing cgroup")
        path = self.path / f"command-{uuid4().hex}"
        path.mkdir()
        return MachineCgroup(path)

    @property
    def populated(self) -> bool:
        return not self._closed and "populated 1" in (self.path / "cgroup.events").read_text()

    def close_if_empty(self) -> bool:
        """Close without killing processes, returning False if still populated or closing."""
        if self._closed:
            return True
        if self._closing is not None or self.populated:
            return False
        self._close_empty()
        return True

    async def close(self) -> None:
        if self._closed:
            return
        if self._closing is None:
            self._closing = own_cleanup(self._close())
        await await_cleanup(self._closing)

    async def _close(self) -> None:
        self.kill_processes()
        async with asyncio.timeout(CLOSE_TIMEOUT):
            while self.populated:
                await asyncio.sleep(0.01)
        self._close_empty()

    def kill_processes(self) -> None:
        """Signal the subtree so callers can reap processes before closing it."""
        if not self._closed:
            (self.path / CGROUP_KILL_FILE).write_text("1")

    def _close_empty(self) -> None:
        self._closed = True
        try:
            if self._pool is None:
                self.path.rmdir()
            else:
                self._pool._recycle(self.path)
        except BaseException:
            self._closed = False
            raise


class LocalCgroupPool:
    """Keep empty machine cgroups online because file-cache charges can pin deleted groups."""

    def __init__(self, parent: Path, max_idle: int):
        self.parent = parent
        self.max_idle = max_idle
        self._idle: list[Path] = []
        self._lock = Lock()

    def acquire(self, *, cpus: int | None, memory_mb: int | None) -> MachineCgroup:
        """Open an empty cgroup and attempt to apply the requested limits."""
        with self._lock:
            path = self._idle.pop() if self._idle else None
        if path is None:
            check_cgroup_parent(self.parent)
            path = self.parent / f"shellbox-{uuid4().hex}"
            path.mkdir()
            try:
                if not (path / CGROUP_KILL_FILE).is_file():
                    raise UnsupportedMachineSpec("Local cgroup cleanup requires kernel cgroup.kill support")
                _apply_resource_limits(self.parent, path, cpus=cpus, memory_mb=memory_mb)
            except BaseException:
                path.rmdir()
                raise
        else:
            try:
                self._reset_limits(path)
                _apply_resource_limits(self.parent, path, cpus=cpus, memory_mb=memory_mb)
            except BaseException:
                self._recycle(path)
                raise
        return MachineCgroup(path, self)

    @staticmethod
    def _reset_limits(path: Path) -> None:
        for name, value in (
            (CPU_MAX_FILE, f"max {CPU_PERIOD}"),
            (MEMORY_MAX_FILE, "max"),
            (MEMORY_SWAP_MAX_FILE, "max"),
            (MEMORY_OOM_GROUP_FILE, "0"),
        ):
            target = path / name
            if target.exists():
                target.write_text(value)

    def _recycle(self, path: Path) -> None:
        with self._lock:
            if len(self._idle) < self.max_idle:
                if any(child.is_dir() for child in path.iterdir()):
                    raise RuntimeError(f"Cannot reuse a cgroup with child groups: {path}")
                self._idle.append(path)
                return
        path.rmdir()
