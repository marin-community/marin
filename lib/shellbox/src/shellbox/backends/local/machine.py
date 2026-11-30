# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Persistent bubblewrap sandboxes over host programs or prepared OCI filesystems.

Host-image commands see the host's programs, read-only or copy-on-write. Prepared
images use their OCI filesystem. Both have private runtime configuration and
writable directories such as ``/app``, ``/tmp``, and ``HOME``.
"""

import asyncio
import errno
import fcntl
import io
import json
import logging
import os
import pwd
import re
import resource
import shutil
import signal
import sys
import tarfile
import tempfile
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast

from shellbox.backends.local import launch, nix
from shellbox.backends.local.cgroup import (
    CgroupLimits,
    LocalCgroupPool,
    MachineCgroup,
    check_cgroup_parent,
    delegated_cgroup_parent,
)
from shellbox.backends.local.disk import LocalDisk, LocalDiskPool
from shellbox.backends.local.images import PreparedLocalImage, cached_local_image
from shellbox.backends.local.python_environment import DEFAULT_PYTHON_VERSION, resolve_python_environment
from shellbox.backends.local.transfers import unpack_local_archive
from shellbox.image import PreparedImage, RegistryImage, host_image_architecture, process_image_cache
from shellbox.machine import (
    DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandSemantics,
    ExecutionRequirements,
    ExitReason,
    HostImage,
    MachineSpec,
    MachineTerminated,
    Mount,
    NetworkPolicy,
    PackageSpec,
    Result,
    UnsupportedMachineSpec,
    check_execution_requirements,
)
from shellbox.process_session import SubprocessSession, acquire_owned, await_cleanup, finish_owned, own_cleanup
from shellbox.task import Task, TaskSpec, single_container_task

logger = logging.getLogger(__name__)

DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Resolve the program through sh, as the container backends do: a missing or unexecutable program
# or working directory becomes a failed command (127 or 126 for the program) rather than an exception.
RUN_SCRIPT = 'cd "$1" || exit; shift; exec "$@"'
LAUNCH_SOURCE = Path(launch.__file__).read_text()
KEEPER_PAYLOAD = """\
read -r ready && [ "$ready" = shellbox-ready ] || exit 1
command -v sleep >/dev/null || { echo "The machine's keeper needs sleep" >&2; exit 1; }
while :
do
    sleep 2147483647 &
    keeper=$!
    wait "$keeper" 2>/dev/null
    while kill -0 "$keeper" 2>/dev/null
    do
        sleep 1
        wait "$keeper" 2>/dev/null
    done
done
"""
"""The guest PID namespace's init, which ``--as-pid-1`` makes PID 1.

The init owns the machine's lifecycle and reaps its orphans. Guest processes
whose parents exit reparent to PID 1, so only the init can collect them, and
guest code observes a dead daemon through ``kill -0`` and ``/proc`` just as it
does on the Docker backend's ``--init``. The init also keeps the sleeper
``sleep 2147483647`` running: grading quiesces spare the machine's PID 1 and
spare exactly that argv, and an init that would exit when the sleeper dies
would close the machine mid-grading.
"""
NPROC_HEADROOM = 256
"""Tasks a command may add beyond the host's task count when it starts; RLIMIT_NPROC counts all of a user's tasks."""
FILE_SIZE_LIMIT = 1 << 30
PROCESS_STOP_TIMEOUT = 1
# Reserve program directories and private configuration paths from caller-supplied mounts.
SYSTEM_DIRECTORIES = (
    "/bin",
    "/etc",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/sbin",
    "/sys",
    "/usr",
)
OVERLAID_DIRECTORIES = ("/bin", "/etc", "/lib", "/lib32", "/lib64", "/libx32", "/sbin", "/usr")
"""The system directories that a copy-on-write machine can write; ``/sys`` stays read-only."""
PRIVATE_SYSTEM_DIRECTORIES = ("/etc", "/sys")
# Copy only runtime configuration. Host credentials, shell startup files, /opt and sysfs are not inputs.
RUNTIME_CONFIGURATION = (
    "/etc/alternatives",
    "/etc/group",
    "/etc/hosts",
    "/etc/ld.so.cache",
    "/etc/localtime",
    "/etc/nsswitch.conf",
    "/etc/passwd",
    "/etc/resolv.conf",
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs",
)
MOUNTINFO = Path("/proc/self/mountinfo")
# Transfers that reach an overlaid directory pass through the sandbox as a tar stream, so they see the machine's
# layer. A file that is a symlink is archived as the file it leads to inside the sandbox, not as the link.
EXTRACT_SCRIPT = 'mkdir -p -- "$1" && exec tar -xof - -C "$1"'
ARCHIVE_SCRIPT = (
    '[ -e "$1" ] || { echo "No such file or directory: $1" >&2; exit 2; }; '
    'if [ -d "$1" ]; then exec tar -cf - -C "$1" .; fi; '
    'exec tar -chf - -C "$(dirname -- "$1")" -- "$(basename -- "$1")"'
)
ARCHIVE_LIMIT_BYTES = 1 << 30
"""The largest download from an overlaid directory, as a tar stream."""
SHARED_MEMORY = "/dev/shm"
"""Python's multiprocessing creates its semaphores here."""
SCRATCH = PurePosixPath("/tmp")
HOME = PurePosixPath("/home/shellbox")
CONTROL_ENVIRONMENT = {"PATH": "/usr/bin:/bin", "HOME": str(HOME), "LANG": "C.UTF-8"}
"""The environment of the backend's own commands, such as transfers; ``MachineSpec.env`` does not reach them."""
ROOT_MODE = 0o755
"""Lets a command that runs as another user traverse the machine's root directory."""
STICKY_WORLD_WRITABLE = 0o1777
PROBE_TIMEOUT = 30
NS_GET_USERNS = 0xB701


class SandboxUnavailable(RuntimeError):
    """No bwrap executable can build a command sandbox on this host."""


class SystemDirectories(StrEnum):
    """How a local machine's commands see the host's system directories."""

    READ_ONLY = "read_only"
    """Bound read-only: a write fails."""
    COPY_ON_WRITE = "copy_on_write"
    """Writable per machine on every directory in ``OVERLAID_DIRECTORIES``.

    Commands see the host's programs, private runtime configuration and their own machine's writes,
    which persist between its commands and which ``close`` discards; the host's files never change.
    Files the host mounts inside overlaid directories stay read-only. Needs overlayfs and a temporary
    directory that is not itself on overlayfs.
    """


def _absolute_path(path: str) -> PurePosixPath:
    if not path.startswith("/"):
        raise ValueError(f"Path must be absolute: {path}")
    return PurePosixPath(os.path.normpath(path))


def _within(path: PurePosixPath, roots: Iterable[str]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


def _copy(source: Path, target: Path) -> None:
    """Copy a file, or a directory's contents, to ``target``, creating its parents."""
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _remove(path: Path) -> None:
    """Remove a private tree after its guest processes have been reclaimed."""
    try:
        shutil.rmtree(path)
    except PermissionError:
        descriptor = os.open(path, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            _unlock_directories(descriptor)
        finally:
            os.close(descriptor)
        shutil.rmtree(path)


def _unlock_directories(descriptor: int) -> None:
    # O_PATH opens even mode000 directories. The proc link refers to this pinned
    # directory, so neither chmod nor traversal can follow a guest symlink out.
    pinned = f"/proc/self/fd/{descriptor}"
    os.chmod(pinned, 0o700)
    with os.scandir(pinned) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            child = os.open(entry.name, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=descriptor)
            try:
                _unlock_directories(child)
            finally:
                os.close(child)


def _overlaid_directories() -> tuple[str, ...]:
    """The overlaid directories this host has; a link into ``/usr`` on a merged-/usr host is not one."""
    return tuple(
        path
        for path in OVERLAID_DIRECTORIES
        if path not in PRIVATE_SYSTEM_DIRECTORIES and os.path.isdir(path) and not os.path.islink(path)
    )


def _layer(layers: Path, directory: str) -> Path:
    return layers / directory.strip("/")


def _prepare_layers(layers: Path) -> None:
    for directory in _overlaid_directories():
        (_layer(layers, directory) / "upper").mkdir(parents=True)
        (_layer(layers, directory) / "work").mkdir()


def _submounts(mountinfo: str, directories: Iterable[str]) -> tuple[str, ...]:
    """The mount points strictly inside ``directories``, parents first, from the text of ``/proc/self/mountinfo``."""
    points = []
    for line in mountinfo.splitlines():
        # The kernel escapes space, tab, newline and backslash in mount points as three octal digits.
        point = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), line.split()[4])
        if any(PurePosixPath(point).is_relative_to(directory) and point != directory for directory in directories):
            points.append(point)
    return tuple(sorted(dict.fromkeys(points), key=lambda point: (point.count("/"), point)))


def read_only_system_mounts() -> tuple[str, ...]:
    """The paths the host mounts inside overlaid directories; copy-on-write machines keep them read-only."""
    return _submounts(MOUNTINFO.read_text(), _overlaid_directories())


def _sandbox_argv(
    bwrap: Path,
    *,
    root: Path,
    layers: Path | None,
    mounts: Iterable[Mount],
    network: NetworkPolicy,
    disk: LocalDisk | None = None,
) -> list[str]:
    """The bwrap invocation that runs the machine's keeper program over ``root``.

    The system directories are read-only, or, with ``layers``, overlaid by the machine's layer of each.
    The program runs without capabilities; as root, bwrap needs no user namespace for its own.
    ``--as-pid-1`` makes the payload itself the guest PID namespace's init: the machine's
    lifecycle keeper must be PID 1, because shared grading quiesces kill every process
    outside their ancestry except PID 1, and a keeper below PID 1 dies with them, closing
    the machine mid-grading. The payload (``KEEPER_PAYLOAD``) keeps the sleeper
    ``sleep 2147483647`` running as its child, for graders that spare machines by that
    exact argv, and reaps the guest's orphaned processes, which reparent to PID 1.
    """
    argv = [str(bwrap), "--unshare-ipc", "--unshare-pid", "--unshare-uts", "--unshare-cgroup-try"]
    if network == NetworkPolicy.DENY:
        argv.append("--unshare-net")
    argv += ["--as-pid-1", "--new-session", "--die-with-parent", "--cap-drop", "ALL"]
    argv += ["--bind", str(root), "/"]
    overlaid = () if layers is None else _overlaid_directories()
    for path in SYSTEM_DIRECTORIES:
        if path in PRIVATE_SYSTEM_DIRECTORIES:
            if path == "/sys" or layers is None:
                argv += ["--ro-bind", str(root / path.lstrip("/")), path]
        elif os.path.islink(path):
            # Merged-/usr hosts link /bin and /lib into /usr; the link keeps paths such as the ELF loader valid.
            argv += ["--symlink", os.readlink(path), path]
        elif path in overlaid:
            assert layers is not None
            layer = _layer(layers, path)
            argv += ["--overlay-src", path, "--overlay", str(layer / "upper"), str(layer / "work"), path]
        else:
            argv += ["--ro-bind-try", path, path]
    # Overlays hide nested host mounts; preserve those inside shared program directories read-only.
    for point in read_only_system_mounts() if overlaid else ():
        argv += ["--ro-bind", point, point]
    argv += ["--dev", "/dev", "--tmpfs", SHARED_MEMORY, "--proc", "/proc"]
    if disk is not None:
        argv += ["--bind", str(disk.data / "shm"), SHARED_MEMORY, "--remount-ro", "/dev"]
    for mount in mounts:
        argv += ["--ro-bind", str(mount.host), str(mount.guest)]
    return argv


def _bwrap_candidates(bwrap: Path | None) -> tuple[Path, ...]:
    """``bwrap`` alone, or the bundled bwrap followed by any bwrap on ``PATH``; the caller probes each in turn."""
    if sys.platform != "linux":
        raise SandboxUnavailable("The local bubblewrap backend requires Linux")
    # This dependency is installed only on Linux.
    from bubblewrap_bin import bwrap_path  # noqa: PLC0415

    if bwrap is not None:
        return (bwrap,)
    system = shutil.which("bwrap")
    return (bwrap_path(), *(() if system is None else (Path(system),)))


def _prepare_sandbox(
    bwrap: Path, system_directories: SystemDirectories, mounts: tuple[Mount, ...], environment: dict[str, str]
) -> str | None:
    """Return why namespace creation or command entry fails, or None when both work."""

    async def probe() -> str | None:
        root, layers = _machine_directories(None, copy_on_write=system_directories is SystemDirectories.COPY_ON_WRITE)
        machine = LocalMachine(
            MachineSpec(HostImage(), workdir="/"),
            bwrap=bwrap,
            root=root,
            layers=layers,
            mounts=mounts,
            environment=environment,
        )
        try:
            try:
                async with asyncio.timeout(PROBE_TIMEOUT):
                    await machine._start_keeper()
                    result = await machine._control("exit 0", PurePosixPath("/"))
            finally:
                await machine.close()
        except (OSError, RuntimeError, TimeoutError) as error:
            if machine._keeper is not None:
                assert machine._keeper.stderr is not None
                stderr = (await machine._keeper.stderr.read()).decode(errors="replace").strip()
                if stderr:
                    return stderr
            return str(error) or type(error).__name__
        if result.exit_code == 0:
            return None
        return result.stderr.decode(errors="replace").strip() or f"exit status {result.exit_code}"

    # Factory construction is synchronous and may run inside an existing event loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, probe()).result()


def _working_bwrap(
    candidates: Iterable[Path],
    system_directories: SystemDirectories,
    mounts: tuple[Mount, ...],
    environment: dict[str, str],
) -> Path:
    errors = []
    for candidate in candidates:
        error = _prepare_sandbox(candidate, system_directories, mounts, environment)
        if error is None:
            return candidate
        errors.append(f"{candidate}: {error}")
    overlay = (
        "Copy-on-write system directories also need overlayfs and a temporary directory that is not on overlayfs. "
        if system_directories == SystemDirectories.COPY_ON_WRITE
        else ""
    )
    raise SandboxUnavailable(
        "No bwrap can sandbox commands on this host. A root process needs CAP_SYS_ADMIN, CAP_NET_ADMIN, no "
        "AppArmor confinement and a seccomp filter that allows pivot_root; another user needs unprivileged "
        "user namespaces. " + overlay + "; ".join(errors)
    )


def _resource_limits(file_size_limit: int = FILE_SIZE_LIMIT) -> list[tuple[int, int]]:
    host_tasks = int(Path("/proc/loadavg").read_text().split()[3].split("/")[1])
    return [
        (resource.RLIMIT_NPROC, host_tasks + NPROC_HEADROOM),
        (resource.RLIMIT_FSIZE, file_size_limit),
        (resource.RLIMIT_CORE, 0),
    ]


def _command_account(user: str | None) -> pwd.struct_passwd | None:
    """The host account a command switches to, or None to run as this process's user."""
    uid = os.geteuid()
    if user is None or user == str(uid):
        return None
    try:
        account = pwd.getpwuid(int(user)) if user.isdigit() else pwd.getpwnam(user)
    except KeyError as error:
        raise UnsupportedMachineSpec(f"The local backend found no host account for user {user}") from error
    if account.pw_uid == uid:
        return None
    if uid != 0:
        raise UnsupportedMachineSpec(f"The local backend runs as uid {uid}; only root can run a command as {user}")
    return account


def _prepare_root(root: Path, workdir: PurePosixPath | None) -> None:
    root.chmod(ROOT_MODE)
    for directory in (*PRIVATE_SYSTEM_DIRECTORIES, "/opt"):
        (root / directory.lstrip("/")).mkdir(parents=True)
    for configuration in RUNTIME_CONFIGURATION:
        source = Path(configuration)
        if source.exists():
            _copy(source, root / configuration.lstrip("/"))
    # Any user may write /tmp and HOME, as in a container image.
    for directory in (SCRATCH, HOME):
        path = root / directory.relative_to("/")
        path.mkdir(parents=True)
        path.chmod(STICKY_WORLD_WRITABLE)
    if workdir is not None:
        (root / workdir.relative_to("/")).mkdir(parents=True, exist_ok=True)


def _archive(source: Path, name: str) -> bytes:
    """A tar stream of ``source`` under ``name``; ``name`` "." takes a directory's contents.

    As ``_copy`` does, a ``source`` that is a symlink contributes what it leads to, and symlinks inside a
    directory stay symlinks.
    """
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        archive.add(os.path.realpath(source), arcname=name)
    return stream.getvalue()


def _pin_init(pid: int, namespace: int) -> int:
    """Pin bwrap's init, verifying its identity through an anchored proc directory."""
    directory = os.open(f"/proc/{pid}", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    descriptor = None
    try:
        descriptor = os.pidfd_open(pid)
        process_namespace = os.open("ns/pid", os.O_RDONLY | os.O_CLOEXEC, dir_fd=directory)
        try:
            if os.fstat(process_namespace).st_ino != namespace:
                raise SandboxUnavailable("Bubblewrap init namespace identity changed")
        finally:
            os.close(process_namespace)
        return descriptor
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        raise
    finally:
        os.close(directory)


class LocalProcessScope:
    """Agent command scope contained by a worker-owned cgroup."""

    def __init__(self, machine: "LocalMachine", group: MachineCgroup):
        self.machine = machine
        self.group = group
        self._closed = False
        self._active: set[asyncio.Task[Result]] = set()
        self._commands: dict[MachineCgroup, asyncio.Task[asyncio.subprocess.Process]] = {}
        self._closing: asyncio.Task[None] | None = None

    async def run(self, command: Command) -> Result:
        if self._closed:
            raise RuntimeError("Process scope is closed")
        self.machine._check_open()
        environment = {**self.machine._environment, **self.machine.spec.env, **command.env}
        task = asyncio.create_task(self.machine._execute(command, environment, scope=self))
        self._active.add(task)
        try:
            return await task
        finally:
            self._active.discard(task)

    async def terminate(self) -> None:
        if self._closing is None:
            self._closed = True
            self._closing = own_cleanup(self._terminate())
        await await_cleanup(self._closing)

    async def _terminate(self) -> None:
        async def stop(group: MachineCgroup, acquisition: asyncio.Task[asyncio.subprocess.Process]) -> None:
            self._commands.pop(group, None)
            process = await finish_owned(acquisition)
            await self.machine._stop_command(process, group)

        await asyncio.gather(*(stop(group, acquisition) for group, acquisition in tuple(self._commands.items())))
        if self._active:
            await asyncio.gather(*tuple(self._active), return_exceptions=True)
        await self.group.close()
        self.machine._scopes.discard(self)


class LocalMachine:
    """A persistent bubblewrap member, with commands entering pinned namespaces."""

    def __init__(
        self,
        spec: MachineSpec,
        *,
        bwrap: Path,
        root: Path,
        layers: Path | None,
        mounts: tuple[Mount, ...],
        environment: dict[str, str],
        image: PreparedLocalImage | None = None,
        bundle: Path | None = None,
        image_overlay: Path | None = None,
        cgroup_parent: Path | None = None,
        cgroup: MachineCgroup | None = None,
        disk: LocalDisk | None = None,
    ):
        self.spec = spec
        self.root = root
        self.layers = layers
        self.mounts = mounts
        self.image = image
        self._bundle = bundle
        self._image_overlay = image_overlay
        self._image_root_proof = None
        if image_overlay is not None:
            self._image_root_proof = ".shellbox-root-" + os.urandom(16).hex()
            (image_overlay / "upper" / self._image_root_proof).write_text(self._image_root_proof)
        self._disk = disk
        self._cgroup_parent = cgroup_parent
        self._cgroup = cgroup
        self._command_cgroups: set[MachineCgroup] = set()
        self._background_cgroups: set[MachineCgroup] = set()
        self._run_commands: dict[MachineCgroup, asyncio.Task[asyncio.subprocess.Process]] = {}
        self._scopes: set[LocalProcessScope] = set()
        self._keeper_cgroup: MachineCgroup | None = None
        self._bwrap = bwrap
        self._environment = environment
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self._task_close: Callable[[], Awaitable[None]] | None = None
        self._keeper: asyncio.subprocess.Process | None = None
        self._keeper_pidfd: int | None = None
        self._init_pidfd: int | None = None
        self._namespaces: tuple[int, ...] = ()
        self._owned_namespaces: tuple[int, ...] = ()
        self._network_namespaces: tuple[int, ...] = ()
        self._root_fd: int | None = None
        self._commands: set[asyncio.subprocess.Process] = set()
        self._sessions: set[SubprocessSession] = set()
        self._watcher: asyncio.Task[None] | None = None

    def _check_open(self) -> None:
        if self._closed:
            raise MachineTerminated("Machine is closed")
        if self._disk is not None:
            self._disk.check_limit()

    def _prepare_cgroup(self) -> None:
        if self._cgroup is None and self._cgroup_parent is not None:
            self._cgroup = MachineCgroup.create(self._cgroup_parent, cpus=self.spec.cpus, memory_mb=self.spec.memory_mb)
        if self._cgroup is not None:
            self._keeper_cgroup = self._cgroup.create_child()
        elif self.spec.cpus is not None or self.spec.memory_mb is not None:
            logger.warning(
                "Local CPU/memory limits cannot be applied without cgroup delegation (cpus=%s, memory_mb=%s)",
                self.spec.cpus,
                self.spec.memory_mb,
            )

    async def _start_keeper(self, peer: "LocalMachine | None" = None) -> None:
        self._prepare_cgroup()
        if self.image is None:
            arguments = _sandbox_argv(
                self._bwrap,
                root=self.root,
                layers=self.layers,
                mounts=self.mounts,
                network=self.spec.network if peer is None else NetworkPolicy.ALLOW,
                disk=self._disk,
            )
        else:
            # As root, a user namespace adds no isolation (uid 0 maps to uid 0 and capabilities are
            # dropped), and it forbids mounting a fresh /proc where the runtime overmounts /proc paths
            # (GPU pods bind /proc/driver/nvidia). The non-root rule below still adds one when needed.
            root_mount = ["--bind", str(self.root), "/"]
            if self._image_overlay is not None:
                root_mount = [
                    "--overlay-src",
                    str(self.image.root),
                    "--overlay",
                    str(self._image_overlay / "upper"),
                    str(self._image_overlay / "work"),
                    "/",
                ]
            arguments = [
                str(self._bwrap),
                *(() if os.geteuid() == 0 else ("--uid", "0", "--gid", "0")),
                "--unshare-ipc",
                "--unshare-pid",
                "--unshare-uts",
                "--unshare-cgroup-try",
                "--as-pid-1",
                "--new-session",
                "--die-with-parent",
                "--cap-drop",
                "ALL",
                *root_mount,
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/dev/shm",
            ]
            if peer is None and self.spec.network is NetworkPolicy.DENY:
                arguments.append("--unshare-net")
            if self._disk is not None:
                arguments += ["--bind", str(self._disk.data / "shm"), SHARED_MEMORY, "--remount-ro", "/dev"]
        # A new user namespace is needed for each independent mount namespace,
        # including members that inherit a peer's network namespace.
        if os.geteuid() != 0 and "--unshare-user" not in arguments:
            arguments.insert(1, "--unshare-user")
        if self.image is None and os.geteuid() != 0:
            arguments[1:1] = ["--uid", str(os.geteuid()), "--gid", str(os.getegid())]
        block_read, block_write = os.pipe()
        allocation = asyncio.create_task(self._allocate_keeper(arguments, peer, block_read, block_write))
        try:
            try:
                await asyncio.shield(allocation)
            except asyncio.CancelledError:
                # Allocation still consumes the startup descriptors until it
                # finishes, even if another cancellation arrives while waiting.
                while not allocation.done():
                    try:
                        await asyncio.shield(allocation)
                    except asyncio.CancelledError:
                        pass
                allocation.result()
                raise
            finally:
                # An unpinned init may be waiting for this barrier and holding
                # stderr open. Withhold its start token and release the barrier
                # before cleanup waits for stderr EOF.
                if self._keeper is not None and self._keeper.stdin is not None:
                    self._keeper.stdin.close()
                os.close(block_read)
                os.close(block_write)
        except BaseException:
            await asyncio.shield(self._close_local())
            raise
        assert self._keeper_pidfd is not None
        self._watcher = asyncio.create_task(self._watch_keeper(os.dup(self._keeper_pidfd)))
        self._watcher.add_done_callback(_log_task_failure)

    async def _allocate_keeper(
        self, arguments: list[str], peer: "LocalMachine | None", block_read: int, block_write: int
    ) -> None:
        with tempfile.TemporaryFile() as information:
            arguments += [
                "--block-fd",
                str(block_read),
                "--info-fd",
                str(information.fileno()),
                "--clearenv",
                "--setenv",
                "PATH",
                self._environment["PATH"],
                "/bin/sh",
                "-c",
                KEEPER_PAYLOAD,
            ]
            prefix = () if peer is None else peer._network_namespaces
            config = {
                "namespaces": prefix,
                "program": arguments,
                "cgroup": None if self._keeper_cgroup is None else str(self._keeper_cgroup.path / "cgroup.procs"),
            }
            with tempfile.TemporaryFile() as configuration:
                configuration.write(json.dumps(config).encode())
                configuration.seek(0)
                self._keeper = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    LAUNCH_SOURCE,
                    str(configuration.fileno()),
                    pass_fds=(configuration.fileno(), information.fileno(), block_read, *prefix),
                    env=CONTROL_ENVIRONMENT,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                self._keeper_pidfd = os.pidfd_open(self._keeper.pid)
            async with asyncio.timeout(PROBE_TIMEOUT):
                while True:
                    # The inherited file description shares bwrap's write
                    # offset; seeking here can corrupt its multi-write JSON.
                    payload = os.pread(information.fileno(), os.fstat(information.fileno()).st_size, 0)
                    if payload:
                        try:
                            status = json.loads(payload)
                            pid = status["child-pid"]
                            if self._init_pidfd is None:
                                self._init_pidfd = _pin_init(pid, status["pid-namespace"])
                            # info-fd is written before bwrap finishes mounting
                            # and pivoting. Pinning root earlier would capture
                            # the host root rather than the guest root.
                            if self._image_overlay is None:
                                expected = self.root.stat()
                                actual = os.stat(f"/proc/{pid}/root")
                                final_root = (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
                            else:
                                assert self._image_root_proof is not None
                                # OverlayFS synthesizes inode and mount-option identities.
                                # Only this guest's private upper contains the unpredictable
                                # proof, and guest code is still blocked at this boundary.
                                proof = os.open(
                                    f"/proc/{pid}/root/{self._image_root_proof}", os.O_RDONLY | os.O_NOFOLLOW
                                )
                                try:
                                    token = self._image_root_proof.encode()
                                    final_root = os.read(proof, len(token) + 1) == token
                                finally:
                                    os.close(proof)
                            expected_uid = 0 if self.image is not None else os.geteuid()
                            mapped = Path(f"/proc/{pid}/uid_map").read_text().splitlines()
                            final_user = any(int(row.split()[0]) == expected_uid for row in mapped)
                            if final_user and final_root:
                                break
                        except json.JSONDecodeError:
                            pass  # bwrap may still be writing its single status document.
                        except FileNotFoundError:
                            pass  # The child already exited; the keeper's exit below reports why.
                    if self._keeper.returncode is not None:
                        assert self._keeper.stderr is not None
                        error = (await self._keeper.stderr.read()).decode(errors="replace")
                        raise SandboxUnavailable(f"Persistent bubblewrap keeper failed: {error.strip()}")
                    await asyncio.sleep(0.01)
            # The keeper cannot be reused after exit: the opened descriptors pin
            # this namespace and root even if the kernel later reuses its PID.
            descriptors = []
            try:
                for namespace in ("user", "net", "ipc", "uts", "mnt", "pid", "cgroup"):
                    descriptors.append(os.open(f"/proc/{pid}/ns/{namespace}", os.O_RDONLY | os.O_CLOEXEC))
                    expected_inode = json.loads(payload).get(f"{namespace}-namespace")
                    if expected_inode is not None and os.fstat(descriptors[-1]).st_ino != expected_inode:
                        raise SandboxUnavailable("Bubblewrap startup namespace identity changed")
                self._root_fd = os.open(f"/proc/{pid}/root", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
                owner = fcntl.ioctl(descriptors[4], NS_GET_USERNS)
                os.set_inheritable(owner, False)
            except BaseException:
                for descriptor in descriptors:
                    os.close(descriptor)
                raise
            self._owned_namespaces = (owner, *descriptors)
            # bwrap drops capabilities by entering a final child user namespace.
            # Join mount/network owners first, then that restricted namespace.
            self._namespaces = (*prefix, owner, *descriptors[1:], descriptors[0])
            self._network_namespaces = (*prefix, owner, descriptors[1])
            if self._image_root_proof is not None:
                # Remove through the pinned overlay, never by changing a mounted
                # upper directory behind OverlayFS. No proof reaches guest code.
                os.unlink(self._image_root_proof, dir_fd=self._root_fd)
            os.write(block_write, b"1")
            assert self._keeper.stdin is not None
            self._keeper.stdin.write(b"shellbox-ready\n")
            await self._keeper.stdin.drain()
            self._keeper.stdin.close()

    async def _watch_keeper(self, descriptor: int) -> None:
        # Process.wait also waits for stderr EOF. Watch process death directly:
        # an orphaned init can keep that pipe open until our cleanup kills it.
        loop = asyncio.get_running_loop()
        exited = loop.create_future()

        def ready() -> None:
            loop.remove_reader(descriptor)
            exited.set_result(None)

        loop.add_reader(descriptor, ready)
        try:
            await exited
        finally:
            loop.remove_reader(descriptor)
            os.close(descriptor)
        if not self._closed:
            await self.close()

    async def run(self, command: Command) -> Result:
        return await self._execute(command, {**self._environment, **self.spec.env, **command.env})

    async def open_process_scope(self) -> LocalProcessScope:
        """Contain scoped commands and detached descendants outside the guest."""
        self._check_open()
        if self._cgroup is None:
            raise UnsupportedMachineSpec("Process scopes require delegated cgroups")
        group = self._cgroup.create_child()
        scope = LocalProcessScope(self, group)
        self._scopes.add(scope)
        return scope

    async def open_process(self, command: Command) -> SubprocessSession:
        """Start a foreground process in the same pinned namespaces as run."""
        if command.stdin or command.timeout is not None:
            raise ValueError("Process sessions own stdin and their lifetime")
        self._check_open()
        environment = {**self._environment, **self.spec.env, **command.env}
        config = self._command_config(command, environment)

        async def acquire() -> SubprocessSession:
            with ExitStack() as resources:
                group = None
                # Keep all private descriptors alive until asyncio returns the child
                # handle. The launcher closes them before executing guest code.
                try:
                    allocation_file = resources.enter_context(tempfile.TemporaryFile())
                    if self._disk is not None:
                        config["disk_status"] = allocation_file.fileno()
                        config["disk_root"] = str(self._disk.data)
                        config["disk_failure_headroom"] = self._disk.failure_headroom_bytes
                    group = self._new_command_cgroup()
                    config["cgroup"] = None if group is None else str(group.path / "cgroup.procs")
                    with tempfile.TemporaryFile() as configuration:
                        configuration.write(json.dumps(config).encode())
                        configuration.seek(0)
                        assert self._root_fd is not None
                        process = await asyncio.create_subprocess_exec(
                            sys.executable,
                            "-I",
                            "-S",
                            "-c",
                            LAUNCH_SOURCE,
                            str(configuration.fileno()),
                            pass_fds=(
                                configuration.fileno(),
                                *((allocation_file.fileno(),) if self._disk is not None else ()),
                                self._root_fd,
                                *dict.fromkeys(self._namespaces),
                            ),
                            env=CONTROL_ENVIRONMENT,
                            stdin=asyncio.subprocess.PIPE,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                            start_new_session=True,
                        )
                except BaseException:
                    resources.close()
                    if group is not None:
                        await finish_owned(own_cleanup(group.close()))
                        self._command_cgroups.discard(group)
                    raise
                self._commands.add(process)

                async def stop() -> None:
                    if group is not None:
                        try:
                            await self._stop_command(process, group)
                            await session.drain_output()
                        finally:
                            self._commands.discard(process)
                            self._sessions.discard(session)
                            with resources:
                                if self._disk is not None:
                                    self._disk.record_report(allocation_file)
                        return
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        async with asyncio.timeout(PROCESS_STOP_TIMEOUT):
                            await process.wait()
                            await session.drain_output()
                    except TimeoutError:
                        # A command can detach from its launcher's process group
                        # and retain the pipes. Reclaim its entire task namespace.
                        await self.close()
                    finally:
                        self._commands.discard(process)
                        self._sessions.discard(session)
                        with resources:
                            if self._disk is not None:
                                self._disk.record_report(allocation_file)

                async def wait() -> int:
                    code = await process.wait()
                    self._check_disk_report(allocation_file)
                    return code

                session = SubprocessSession(process, stop=stop, stderr_limit=command.output_limit_bytes, wait=wait)
                self._sessions.add(session)
                resources = resources.pop_all()
                return session

        return await acquire_owned(asyncio.create_task(acquire()))

    def _check_disk_report(self, report: BinaryIO) -> None:
        if self._disk is None:
            return
        self._disk.check_limit(None if report.closed else report)

    async def _control(
        self,
        script: str,
        path: PurePosixPath,
        *,
        stdin: bytes = b"",
        output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    ) -> Result:
        return await self._execute(
            Command(
                ("/bin/sh", "-c", script, "sh", str(path)), cwd="/", stdin=stdin, output_limit_bytes=output_limit_bytes
            ),
            {**CONTROL_ENVIRONMENT, "PATH": self._environment["PATH"]},
        )

    def _command_config(self, command: Command, environment: dict[str, str]) -> dict:
        self._check_open()
        if not command.argv:
            raise ValueError("Command argv is empty")
        if command.output_limit_bytes < 0:
            raise ValueError("Output limit must be nonnegative")
        if self.image is not None:
            if command.user not in (None, "0", "0:0"):
                raise UnsupportedMachineSpec("Prepared local images currently support only root USER")
            account = None
        else:
            selected = _command_account(command.user)
            account = None if selected is None else (selected.pw_uid, selected.pw_gid)
        config = {
            "namespaces": self._namespaces,
            "root": self._root_fd,
            "limits": _resource_limits(
                self.spec.storage_mb * 1024 * 1024 if self.spec.storage_mb is not None else FILE_SIZE_LIMIT
            ),
            "account": account,
            "script": RUN_SCRIPT,
            "cwd": command.cwd or self.spec.workdir or "/",
            "argv": command.argv,
            "environment": environment,
            "cgroup": None,
        }
        if any("\0" in argument for argument in (*command.argv, *environment, *environment.values())):
            raise ValueError("Sandbox arguments cannot contain NUL bytes")
        return config

    def _new_command_cgroup(self) -> MachineCgroup | None:
        if self._cgroup is None:
            return None
        for group in tuple(self._background_cgroups):
            if group.release_if_empty():
                self._background_cgroups.discard(group)
                self._command_cgroups.discard(group)
                self._run_commands.pop(group, None)
        group = self._cgroup.create_child()
        self._command_cgroups.add(group)
        return group

    async def _stop_command(self, process: asyncio.subprocess.Process, group: MachineCgroup) -> None:
        # Stop the trusted launcher first: it may not yet have joined its cgroup
        # when subprocess acquisition returns. It must never fork after cleanup.
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await group.close()
        self._command_cgroups.discard(group)
        self._background_cgroups.discard(group)
        self._run_commands.pop(group, None)
        await process.wait()

    async def quiesce_commands(self) -> None:
        """Stop all run commands and their background work, preserving process sessions.

        Requires delegated cgroups. Call after stopping agent command submission,
        before collecting outputs or starting verification in this machine.
        """
        if self._closed:
            raise MachineTerminated("Machine is closed")
        if self._cgroup is None:
            raise UnsupportedMachineSpec("Command quiescence requires delegated cgroups")

        async def stop(group: MachineCgroup, acquisition: asyncio.Task[asyncio.subprocess.Process]) -> None:
            process = await finish_owned(acquisition)
            if group in self._command_cgroups:
                await self._stop_command(process, group)

        async def cleanup() -> None:
            async with asyncio.TaskGroup() as pending:
                for group, acquisition in tuple(self._run_commands.items()):
                    pending.create_task(stop(group, acquisition))

        await await_cleanup(own_cleanup(cleanup()))

    async def _execute(
        self, command: Command, environment: dict[str, str], *, scope: LocalProcessScope | None = None
    ) -> Result:
        if scope is not None and scope._closed:
            raise RuntimeError("Process scope is closed")
        config = self._command_config(command, environment)
        # Anonymous output files let a successful foreground command finish even
        # when its background services keep stdout open. RLIMIT_FSIZE bounds writers.
        status_read, status_write = os.pipe()
        with (
            os.fdopen(status_read, "rb", buffering=0) as status,
            os.fdopen(status_write, "wb", buffering=0) as status_writer,
            tempfile.TemporaryFile() as configuration,
            tempfile.TemporaryFile() as allocation_file,
            self._disk.spool() if self._disk is not None else tempfile.TemporaryFile() as stdout_file,
            self._disk.spool() if self._disk is not None else tempfile.TemporaryFile() as stderr_file,
            self._disk.spool() if self._disk is not None else tempfile.TemporaryFile() as stdin_file,
        ):
            config["status"] = status_write
            if self._disk is not None:
                config["disk_status"] = allocation_file.fileno()
                config["disk_root"] = str(self._disk.data)
                config["disk_failure_headroom"] = self._disk.failure_headroom_bytes
            # Reports are written before the launcher exits. A nonblocking read
            # cannot be held open by a process that inherited another pipe end.
            os.set_blocking(status_read, False)
            try:
                stdin_file.write(command.stdin)
                stdin_file.seek(0)
            except OSError as error:
                if self._disk is not None and error.errno in (errno.ENOSPC, errno.EDQUOT):
                    self._disk.record_failure()
                    self._disk.check_limit()
                raise
            assert self._root_fd is not None
            group = scope.group.create_child() if scope is not None else self._new_command_cgroup()
            config["cgroup"] = None if group is None else str(group.path / "cgroup.procs")
            configuration.write(json.dumps(config).encode())
            configuration.seek(0)
            acquisition = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    LAUNCH_SOURCE,
                    str(configuration.fileno()),
                    pass_fds=(
                        configuration.fileno(),
                        status_write,
                        *((allocation_file.fileno(),) if self._disk is not None else ()),
                        self._root_fd,
                        *dict.fromkeys(self._namespaces),
                    ),
                    env=CONTROL_ENVIRONMENT,
                    stdin=stdin_file,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    start_new_session=True,
                )
            )
            if group is not None:
                if scope is None:
                    self._run_commands[group] = acquisition
                else:
                    scope._commands[group] = acquisition
            process = None
            try:
                async with asyncio.timeout(command.timeout):
                    process = await asyncio.shield(acquisition)
                    self._commands.add(process)
                    status_writer.close()
                    await process.wait()
            except BaseException as interruption:

                async def cleanup() -> None:
                    nonlocal process
                    if process is None:
                        # A child may already have forked before asyncio hands
                        # back its handle. Own that handle before closing its
                        # namespace or the private configuration descriptors.
                        process = await finish_owned(acquisition)
                        self._commands.add(process)
                    status_writer.close()
                    if group is not None:
                        if scope is not None:
                            scope._commands.pop(group, None)
                        await self._stop_command(process, group)
                    elif not self._closed:
                        # Teardown unmounts the quota filesystem after killing
                        # the child. Release our spool references before then.
                        stdout_file.close()
                        stderr_file.close()
                        stdin_file.close()
                        await self.close()
                    await process.wait()

                try:
                    await finish_owned(own_cleanup(cleanup()))
                except BaseException as cleanup_error:
                    if isinstance(interruption, TimeoutError):
                        raise RuntimeError("Cannot confirm timed-out command cleanup") from cleanup_error
                    interruption.add_note(f"Command cleanup failed ({type(cleanup_error).__name__})")
                if isinstance(interruption, TimeoutError):
                    return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
                raise
            finally:
                if process is not None:
                    self._commands.discard(process)
                if scope is not None and group is not None and group in scope._commands and not self._closed:
                    if not group.populated:
                        await group.close()
                        scope._commands.pop(group, None)
                if scope is None and group is not None and not self._closed and group in self._command_cgroups:
                    if group.populated:
                        self._background_cgroups.add(group)
                    else:
                        await group.close()
                        self._command_cgroups.discard(group)
                        self._run_commands.pop(group, None)
            self._check_open()
            if error := status.read(launch.SETUP_ERROR_LIMIT_BYTES):
                raise RuntimeError(
                    f"Cannot start the command in the machine's sandbox: {error.decode(errors='replace')}"
                )
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read(command.output_limit_bytes + 1)
            stderr = stderr_file.read(command.output_limit_bytes + 1)
            self._check_disk_report(allocation_file)
        assert process.returncode is not None
        code = process.returncode
        return Result(
            128 - code if code < 0 else code,
            stdout[: command.output_limit_bytes],
            stderr[: command.output_limit_bytes],
            len(stdout) > command.output_limit_bytes,
            len(stderr) > command.output_limit_bytes,
            ExitReason.EXITED,
        )

    async def upload(self, source: Path, target: str) -> None:
        self._check_open()
        path = _absolute_path(target)
        if self.image is None:
            writable_system = self.layers is not None and _within(path, OVERLAID_DIRECTORIES)
            if (_within(path, SYSTEM_DIRECTORIES) and not writable_system) or any(
                path.is_relative_to(mount.guest) for mount in self.mounts
            ):
                raise UnsupportedMachineSpec(f"The local backend's {target} is a read-only host path")
        name = "." if source.is_dir() else path.name
        stream = await asyncio.to_thread(_archive, source, name)
        result = await self._control(EXTRACT_SCRIPT, path if source.is_dir() else path.parent, stdin=stream)
        if result.exit_code != 0:
            raise RuntimeError(f"Cannot upload to {target}: {result.stderr.decode(errors='replace').strip()}")

    async def download(self, source: str, target: Path) -> None:
        self._check_open()
        path = _absolute_path(source)
        if self.image is None and path == PurePosixPath("/"):
            raise UnsupportedMachineSpec("A host-program machine cannot download its entire system root")
        result = await self._control(ARCHIVE_SCRIPT, path, output_limit_bytes=ARCHIVE_LIMIT_BYTES)
        if result.exit_code != 0:
            raise RuntimeError(result.stderr.decode(errors="replace").strip())
        if result.stdout_truncated:
            raise RuntimeError(f"{source} exceeds the {ARCHIVE_LIMIT_BYTES}-byte download limit")
        await asyncio.to_thread(unpack_local_archive, result.stdout, target, source_name=path.name)

    async def close(self) -> None:
        if self._task_close is not None:
            await self._task_close()
            return
        await self._close_local()

    async def _close_local(self) -> None:
        if self._closing is None:
            self._closed = True
            self._closing = asyncio.create_task(self._destroy())
        await asyncio.shield(self._closing)

    async def _destroy(self) -> None:
        await asyncio.gather(*(scope.terminate() for scope in tuple(self._scopes)))
        # Let bwrap reap its guest init before killing the host launcher. A
        # cgroup-wide kill first can orphan that init before bwrap reaps it.
        if self._init_pidfd is not None:
            try:
                signal.pidfd_send_signal(self._init_pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if self._keeper is not None:
                try:
                    async with asyncio.timeout(PROCESS_STOP_TIMEOUT):
                        await self._keeper.wait()
                except TimeoutError:
                    logger.warning("Guest init exited without releasing its host launcher; forcing cleanup")
        if self._cgroup is not None:
            self._cgroup.kill()
        if self._keeper_pidfd is not None:
            try:
                signal.pidfd_send_signal(self._keeper_pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass

        # Process.wait also waits for buffered pipe output. Read through the
        # session lock so shutdown can run alongside a caller or session.close.
        # Calling session.close here would recurse when its stop escalates here.
        async with asyncio.TaskGroup() as pending:
            for session in tuple(self._sessions):
                pending.create_task(session.drain_output())
            if self._keeper is not None:
                pending.create_task(self._keeper.wait())
            for process in tuple(self._commands):
                pending.create_task(process.wait())
        if self._cgroup is not None:
            await asyncio.gather(*(group.close() for group in tuple(self._command_cgroups)))
            if self._keeper_cgroup is not None:
                await self._keeper_cgroup.close()
            await self._cgroup.release()
        if self._keeper_pidfd is not None:
            os.close(self._keeper_pidfd)
        if self._init_pidfd is not None:
            os.close(self._init_pidfd)
        # Prefix descriptors belong to the first member and are closed by it.
        for descriptor in self._owned_namespaces:
            os.close(descriptor)
        if self._root_fd is not None:
            os.close(self._root_fd)
        if self._disk is not None:
            await asyncio.to_thread(self._disk.close)
        else:
            await asyncio.to_thread(_remove, self._bundle or self.root)
            if self.layers is not None:
                await asyncio.to_thread(_remove, self.layers)


def _check_mounts(mounts: tuple[Mount, ...]) -> None:
    """Every mount names an existing host path and an absolute guest path outside system directories and other mounts.

    bwrap creates a mount point by mkdir, which fails inside a directory it has already bound read-only.
    """
    missing = [str(mount.host) for mount in mounts if not mount.host.exists()]
    if missing:
        raise ValueError(f"Mounted host paths do not exist: {', '.join(missing)}")
    for mount in mounts:
        if not mount.guest.is_absolute():
            raise UnsupportedMachineSpec(f"The local backend mounts only at absolute guest paths: {mount.guest}")
        if _within(mount.guest, SYSTEM_DIRECTORIES):
            raise UnsupportedMachineSpec(f"The local backend cannot mount inside a host system directory: {mount.guest}")
        if any(other is not mount and mount.guest.is_relative_to(other.guest) for other in mounts):
            raise UnsupportedMachineSpec(f"The local backend's mount {mount.guest} lies inside another mount")


def _check_spec(
    spec: MachineSpec, disk_pool: LocalDiskPool | None = None
) -> HostImage | PackageSpec | PreparedImage | RegistryImage:
    if not isinstance(spec.source, (HostImage, PackageSpec, PreparedImage, RegistryImage)):
        raise UnsupportedMachineSpec(
            "The local backend requires HostImage, PackageSpec, or a prepared/pinned OCI image, "
            f"not {type(spec.source).__name__}"
        )
    if spec.storage_mb is not None and disk_pool is None:
        raise UnsupportedMachineSpec("LOCAL storage_mb requires an explicitly configured, host-verified disk_root")
    if spec.gpus:
        raise UnsupportedMachineSpec("The local backend does not provide GPU allocations")
    if spec.memory_mb is not None and spec.memory_mb <= 0:
        raise ValueError("Local memory_mb must be positive")
    if (
        isinstance(spec.source, RegistryImage)
        and re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", spec.source.reference) is None
    ):
        raise UnsupportedMachineSpec("Local registry images must be pinned by sha256 digest")
    return spec.source


def check_local_environment(
    requirements: ExecutionRequirements,
    spec: MachineSpec,
    *,
    cgroup_parent: Path | None = None,
    disk_pool: LocalDiskPool | None = None,
) -> None:
    """Check local execution support without acquiring a bubblewrap sandbox."""
    source = _check_spec(spec, disk_pool)
    origin = source.source if isinstance(source, PreparedImage) else source
    reference = origin.reference if isinstance(origin, RegistryImage) else None
    capabilities = LINUX_PROCESS_CAPABILITIES
    if cgroup_parent is not None:
        check_cgroup_parent(cgroup_parent)
        capabilities = capabilities | {"retained_command_cancellation", "process_scope"}
    check_execution_requirements(
        requirements,
        spec,
        semantics=CommandSemantics.LINUX_PROCESS,
        capabilities=capabilities,
        image_reference=reference,
    )


class LocalMachineFactory:
    """Run trusted commands on this host in bubblewrap sandboxes, any number of machines at a time.

    A machine's commands see the host's programs and private runtime configuration as
    ``system_directories`` says: read-only by default, or writable per machine. They see each directory
    in ``read_only`` at its own path, read-only, and each ``Mount`` of a ``HostImage`` at its guest path,
    read-only; a guest path inside a system directory is refused. Every other path, including ``/tmp``
    and ``HOME``, lies in a root directory of the machine's own that is removed by
    ``close``; no other host file is visible. The caller keeps each ``read_only`` directory self-contained:
    a symlink that leads out of the mounted directories does not resolve in the sandbox.
    ``build_python_environment`` builds such a directory for a Python interpreter and its packages.

    Commands never inherit the host's environment: they get ``bin_dirs`` ahead of a standard ``PATH``,
    ``HOME``, ``LANG``, ``PYTHONHASHSEED`` when the factory has a ``hash_seed``, and the spec's and
    command's variables. ``bin_dirs`` only sets ``PATH``; a directory outside the mounted ones is not
    visible to commands. The factory discovers a writable cgroup delegation inside the worker's own
    unit or container scope for command containment and attempts aggregate CPU and memory limits
    there. When the scope directly contains the worker's processes, discovery moves them into a child
    leaf group so the scope can enable controllers for children; sandbox groups become siblings of
    that leaf and never reach a parent above the container. Unavailable limits produce warnings.
    ``cgroup_parent`` overrides discovery. ``disk_pool`` enables host-probed ext4
    loop filesystems for declared storage_mb, including all writable layers.

    ``bwrap`` names the executable to use. By default the factory takes the first of the bundled bwrap
    and any bwrap on ``PATH`` that can build a sandbox on this host, and raises ``SandboxUnavailable``
    when none can.

    Prepared images use private rootless umoci bundles, without host program mounts. Registry inputs
    must be digest pinned. Only numeric root image users are supported. ``ttl`` bounds the lifetime of
    a task. With delegated cgroups, command interruption preserves the task;
    without delegation it closes every container in the task.
    """

    backend: Backend = Backend.LOCAL

    def __init__(
        self,
        *,
        read_only: tuple[Path, ...] = (),
        bin_dirs: tuple[Path, ...] = (),
        bwrap: Path | None = None,
        hash_seed: str | None = None,
        package_cache: Path | None = None,
        python_version: str = DEFAULT_PYTHON_VERSION,
        system_directories: SystemDirectories = SystemDirectories.READ_ONLY,
        ttl: float | None = None,
        image_cache: Path | None = None,
        authfile: Path | None = None,
        policy: Path | None = None,
        umoci: Path = Path("umoci"),
        cgroup_parent: Path | None = None,
        cgroup_pool_size: int | None = None,
        disk_pool: LocalDiskPool | None = None,
    ):
        if ttl is not None and ttl <= 0:
            raise ValueError("Local machine TTL must be positive")
        self.ttl = ttl
        self.disk_pool = disk_pool
        self.cgroup_parent = delegated_cgroup_parent() if cgroup_parent is None else cgroup_parent.resolve()
        if self.cgroup_parent is not None:
            check_cgroup_parent(self.cgroup_parent)
        self.cgroup_pool = (
            LocalCgroupPool(self.cgroup_parent, cgroup_pool_size)
            if self.cgroup_parent is not None and cgroup_pool_size is not None
            else None
        )
        # Local guests run the host's own binaries, so they pull the host's image platform.
        self.image_cache = process_image_cache(
            image_cache or Path.home() / ".cache/shellbox/images", authfile, policy, host_image_architecture()
        )
        self.umoci = umoci
        self.read_only = tuple(directory.absolute() for directory in read_only)
        missing = [str(directory) for directory in self.read_only if not directory.is_dir()]
        if missing:
            raise ValueError(f"Read-only directories do not exist: {', '.join(missing)}")
        self.bin_dirs = tuple(directory.absolute() for directory in bin_dirs)
        self.hash_seed = hash_seed
        self.package_cache = package_cache if package_cache is not None else Path.home() / ".cache/shellbox/python"
        self.python_version = python_version
        self.system_directories = system_directories
        candidates = _bwrap_candidates(bwrap)
        self._system_mounts, self._system_bin_dirs = nix.system_programs()
        environment = {
            **CONTROL_ENVIRONMENT,
            "PATH": os.pathsep.join((DEFAULT_PATH, *map(str, self._system_bin_dirs))),
        }
        self.bwrap = _working_bwrap(candidates, system_directories, self._system_mounts, environment)
        logger.info("Local backend sandboxes commands with %s, system directories %s", self.bwrap, system_directories)

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        check_local_environment(requirements, spec, cgroup_parent=self.cgroup_parent, disk_pool=self.disk_pool)

    async def _reserve_cgroups(self, spec: TaskSpec) -> dict[str, MachineCgroup]:
        if self.cgroup_pool is None:
            return {}
        groups = await self.cgroup_pool.acquire_many(
            tuple(CgroupLimits(container.machine.cpus, container.machine.memory_mb) for container in spec.containers)
        )
        return dict(zip((container.name for container in spec.containers), groups, strict=True))

    async def create(self, spec: MachineSpec) -> LocalMachine:
        task = await self.create_task(single_container_task(spec))
        return cast(LocalMachine, task.primary)

    async def create_task(self, spec: TaskSpec) -> Task:
        """Start named containers with private filesystems and one network."""
        for container in spec.containers:
            _check_spec(container.machine, self.disk_pool)
        if len(spec.containers) > 1 and spec.network is not NetworkPolicy.DENY:
            raise UnsupportedMachineSpec("Local multi-container tasks require denied external networking")
        if any(re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", container.name) is None for container in spec.containers):
            raise UnsupportedMachineSpec("Local container names must match [a-z][a-z0-9_-]{0,62}")
        primary = spec.primary_container
        if primary.entrypoint is not None or primary.arguments is not None:
            raise UnsupportedMachineSpec("The local task's primary container does not support startup overrides")
        cgroups = await self._reserve_cgroups(spec)
        members: list[LocalMachine] = []
        monitors: list[asyncio.Task[Result]] = []
        expiry: asyncio.Task[None] | None = None
        closing_tasks: set[asyncio.Task[None]] = set()

        async def close() -> None:
            if expiry is not None:
                expiry.cancel()
            await asyncio.gather(*(member._close_local() for member in members))
            await asyncio.gather(*(group.close() for group in cgroups.values()))
            for monitor in monitors:
                if not monitor.done():
                    monitor.cancel()
            await asyncio.gather(*monitors, return_exceptions=True)

        try:
            aliases = "127.0.0.1 localhost " + " ".join(container.name for container in spec.containers) + "\n"
            primary_machine = await self._create(primary.machine, aliases=aliases, cgroup=cgroups.get(primary.name))
            members.append(primary_machine)
            containers = {primary.name: primary_machine}
            for container in spec.containers:
                if container.name == primary.name:
                    continue
                member = await self._create(
                    container.machine, peer=primary_machine, aliases=aliases, cgroup=cgroups.get(container.name)
                )
                members.append(member)
                containers[container.name] = member
            task = Task(containers, spec, close)
            for member in members:
                member._task_close = task.close
            for container in spec.containers:
                if container.name == primary.name:
                    continue
                member = containers[container.name]
                image = member.image
                entrypoint = (
                    container.entrypoint
                    if container.entrypoint is not None
                    else (() if image is None else image.entrypoint)
                )
                arguments = container.arguments
                if arguments is None:
                    arguments = image.arguments if container.entrypoint is None and image is not None else ()
                if not entrypoint and not arguments:
                    raise UnsupportedMachineSpec(f"Container {container.name} has no startup command")
                monitor = asyncio.create_task(member.run(Command((*entrypoint, *arguments))))
                monitor.add_done_callback(lambda finished: _companion_finished(task, finished, closing_tasks))
                monitors.append(monitor)
            if self.ttl is not None:
                expiry = asyncio.create_task(_expire(task.close, self.ttl))
            return task
        except BaseException:
            await finish_owned(own_cleanup(close()))
            raise

    async def _create(
        self,
        spec: MachineSpec,
        peer: LocalMachine | None = None,
        aliases: str | None = None,
        cgroup: MachineCgroup | None = None,
    ) -> LocalMachine:
        source = _check_spec(spec, self.disk_pool)
        if isinstance(source, (PreparedImage, RegistryImage)):
            return await self._create_image(spec, source, peer, aliases, cgroup=cgroup)

        host = source if isinstance(source, HostImage) else HostImage()
        if isinstance(source, PackageSpec) and source.pypi_packages is not None:
            installed = await asyncio.to_thread(
                resolve_python_environment, self.package_cache, source.pypi_packages, self.python_version
            )
            host = HostImage(read_only=(installed.root,), bin_dirs=(installed.bin_dir,))
        # A read-only directory is a mount at its own path; the factory's and the image's may name the same one.
        read_only = dict.fromkeys((*self.read_only, *(directory.absolute() for directory in host.read_only)))
        mounts = tuple(
            dict.fromkeys(
                (
                    *self._system_mounts,
                    *(Mount(directory, PurePosixPath(directory)) for directory in read_only),
                    *(Mount(mount.host.absolute(), mount.guest) for mount in host.mounts),
                )
            )
        )
        _check_mounts(mounts)
        workdir = _absolute_path(spec.workdir or "/")
        copy_on_write = self.system_directories == SystemDirectories.COPY_ON_WRITE
        overlaid_workdir = copy_on_write and _within(workdir, OVERLAID_DIRECTORIES)
        if (_within(workdir, SYSTEM_DIRECTORIES) and not overlaid_workdir) or any(
            workdir.is_relative_to(mount.guest) for mount in mounts
        ):
            raise UnsupportedMachineSpec(f"The local backend's workdir {spec.workdir} is a read-only host path")
        # A workdir in an overlaid directory is made by a command once the machine runs, so it lands in the layer.
        disk = await self._allocate_disk(spec)
        try:
            root, layers = _machine_directories(
                None if overlaid_workdir else workdir, copy_on_write=copy_on_write, disk=disk
            )
        except BaseException:
            if disk is not None:
                await finish_owned(own_cleanup(asyncio.to_thread(disk.close)))
            raise
        try:
            if aliases is not None:
                # The copied host file can be read-only, as on NixOS.
                (root / "etc/hosts").unlink(missing_ok=True)
                (root / "etc/hosts").write_text(aliases)
            environment = {
                "PATH": os.pathsep.join(
                    [
                        *(str(directory.absolute()) for directory in host.bin_dirs),
                        *map(str, self.bin_dirs),
                        DEFAULT_PATH,
                        *map(str, self._system_bin_dirs),
                    ]
                ),
                "HOME": str(HOME),
                "LANG": "C.UTF-8",
            }
            if self.hash_seed is not None:
                environment["PYTHONHASHSEED"] = self.hash_seed
            machine = LocalMachine(
                spec,
                bwrap=self.bwrap,
                root=root,
                layers=layers,
                mounts=mounts,
                environment=environment,
                cgroup_parent=self.cgroup_parent,
                cgroup=cgroup,
                disk=disk,
            )
        except BaseException:
            if disk is not None:
                await finish_owned(own_cleanup(asyncio.to_thread(disk.close)))
            else:
                _remove(root)
                if layers is not None:
                    _remove(layers)
            raise
        tools = source.tools if isinstance(source, PackageSpec) else ()
        try:
            await machine._start_keeper(peer)
            await _start(machine, workdir if overlaid_workdir else None, tools)
        except BaseException:
            await machine.close()
            raise
        return machine

    async def _create_image(
        self,
        spec: MachineSpec,
        source: PreparedImage | RegistryImage,
        peer: LocalMachine | None,
        aliases: str | None,
        cgroup: MachineCgroup | None = None,
    ) -> LocalMachine:
        if self.read_only or self.bin_dirs or self.system_directories is not SystemDirectories.READ_ONLY:
            raise UnsupportedMachineSpec("Prepared local images cannot use host program mounts or overlays")
        disk = await self._allocate_disk(spec)
        parent = disk.directory if disk is not None else Path(tempfile.mkdtemp(prefix="shellbox-image-"))
        bundle = parent / "bundle"
        machine = None

        async def prepare() -> PreparedLocalImage:
            prepared = (
                source
                if isinstance(source, PreparedImage)
                else await asyncio.to_thread(self.image_cache.prepare, source)
            )
            image = await asyncio.to_thread(
                cached_local_image, prepared, self.image_cache.directory / "local-lowers", umoci=self.umoci
            )
            if disk is None:
                # Keep the immutable image once per digest. Every guest gets only
                # its own writable upper layer, including guests without a quota.
                for name in ("rootfs", "upper", "work"):
                    (bundle / name).mkdir(parents=True)
                return image
            root = await asyncio.to_thread(disk.overlay, image.root)
            return replace(image, root=root)

        preparation = asyncio.create_task(prepare())
        try:
            image = await asyncio.shield(preparation)
            if image.user not in (None, "", "0", "0:0"):
                raise UnsupportedMachineSpec("Prepared local images currently support only root USER")
            effective = replace(spec, workdir=spec.workdir or image.workdir)
            machine = LocalMachine(
                effective,
                bwrap=self.bwrap,
                root=bundle / "rootfs" if disk is None else image.root,
                layers=None,
                mounts=(),
                environment={"PATH": DEFAULT_PATH, "HOME": "/root", **image.environment},
                image=image,
                bundle=parent,
                image_overlay=bundle if disk is None else None,
                cgroup_parent=self.cgroup_parent,
                cgroup=cgroup,
                disk=disk,
            )
            await machine._start_keeper(peer)
            if aliases is not None:
                hosts = await machine._control(
                    "mkdir -p /etc && cat > /etc/hosts", PurePosixPath("/"), stdin=aliases.encode()
                )
                if hosts.exit_code != 0:
                    raise RuntimeError(f"Cannot prepare task aliases: {hosts.stderr.decode(errors='replace')}")
            result = await machine._control('mkdir -p -- "$1"', _absolute_path(effective.workdir))
            if result.exit_code != 0:
                raise RuntimeError(f"Cannot create image workdir: {result.stderr.decode(errors='replace')}")
            return machine
        except BaseException as error:
            # A cancelled to_thread still writes its bundle. Reclaim it only
            # after the trusted unpacker has stopped.
            async def cleanup() -> None:
                try:
                    await preparation
                finally:
                    if machine is not None:
                        await machine._close_local()
                    else:
                        if disk is not None:
                            await asyncio.to_thread(disk.close)
                        else:
                            await asyncio.to_thread(_remove, parent)

            try:
                await finish_owned(own_cleanup(cleanup()))
            except BaseException as cleanup_error:
                if cleanup_error is not error:
                    error.add_note(f"Local image cleanup failed ({type(cleanup_error).__name__})")
            raise

    async def _allocate_disk(self, spec: MachineSpec) -> LocalDisk | None:
        if spec.storage_mb is None:
            return None
        assert self.disk_pool is not None
        allocation = asyncio.create_task(asyncio.to_thread(self.disk_pool.create, spec.storage_mb))
        try:
            return await asyncio.shield(allocation)
        except BaseException:

            async def cleanup() -> None:
                disk = await allocation
                await asyncio.to_thread(disk.close)

            await finish_owned(own_cleanup(cleanup()))
            raise


async def _expire(close: Callable[[], Awaitable[None]], ttl: float) -> None:
    await asyncio.sleep(ttl)
    await close()


def _log_task_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        if isinstance(error, MachineTerminated):
            return  # Closing a task interrupts its still-running companion monitors.
        logger.error("Local sandbox lifecycle failed", exc_info=(type(error), error, error.__traceback__))


def _companion_finished(task: Task, monitor: asyncio.Task[Result], closing_tasks: set[asyncio.Task[None]]) -> None:
    _log_task_failure(monitor)
    reclaim = asyncio.create_task(task.close())
    closing_tasks.add(reclaim)
    reclaim.add_done_callback(closing_tasks.discard)
    reclaim.add_done_callback(_log_task_failure)


def _machine_directories(
    workdir: PurePosixPath | None, *, copy_on_write: bool, disk: LocalDisk | None = None
) -> tuple[Path, Path | None]:
    """A new machine's root, with ``workdir`` made in it, and its layers when its system directories are overlaid."""
    root = disk.data / "root" if disk is not None else Path(tempfile.mkdtemp(prefix="shellbox-local-"))
    root.mkdir(exist_ok=True)
    layers = None
    try:
        _prepare_root(root, workdir)
        if copy_on_write:
            layers = disk.data / "layers" if disk is not None else Path(tempfile.mkdtemp(prefix="shellbox-layers-"))
            _prepare_layers(layers)
    except BaseException:
        _remove(root)
        if layers is not None:
            _remove(layers)
        raise
    return root, layers


async def _start(machine: LocalMachine, overlaid_workdir: PurePosixPath | None, tools: tuple[str, ...]) -> None:
    """Make a workdir that lies in the machine's layer, then check that each requested tool runs."""
    if overlaid_workdir is not None:
        made = await machine._control('exec mkdir -p -- "$1"', overlaid_workdir)
        if made.exit_code != 0:
            raise RuntimeError(f"Cannot create workdir {overlaid_workdir}: {made.stderr.decode(errors='replace')}")
    if not tools:
        return
    result = await machine.run(
        Command(
            (
                "/bin/sh",
                "-c",
                'for tool do path=$(command -v "$tool") && test -x "$path" || exit; done',
                "sh",
                *tools,
            )
        )
    )
    if result.exit_code != 0:
        raise UnsupportedMachineSpec("Requested tools must be executable in the sandbox PATH")
