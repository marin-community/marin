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
import select
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import cast

from shellbox.backends.local import launch, nix
from shellbox.backends.local.cgroup import LocalCgroupPool, MachineCgroup, check_cgroup_parent, delegated_cgroup_parent
from shellbox.backends.local.images import (
    IMAGE_CACHE_HOME_SUBDIR,
    UNPACK_CACHE_SUBDIR,
    PreparedLocalImage,
    clone_rootfs,
    image_bundle_parent,
    reflink_supported,
    unpack_cached_rootfs,
)
from shellbox.backends.local.python_environment import DEFAULT_PYTHON_VERSION, resolve_python_environment
from shellbox.backends.local.transfers import unpack_local_archive
from shellbox.image import PreparedImage, RegistryImage, process_image_cache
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
KEEPER_DIAGNOSTIC_BYTES = 16_384
MAX_IDLE_CGROUPS = 1024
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


def _image_user_namespace_argv() -> tuple[str, ...]:
    # Root uses the same mount authority as HostImage: a new user namespace
    # locks inherited proc overmounts (for example NVIDIA's) against a fresh
    # procfs mount. Non-root callers still need a namespace mapping guest UID 0.
    if os.geteuid() == 0:
        return ()
    return ("--unshare-user", "--uid", "0", "--gid", "0")


def _probe_overlay_support(bwrap: Path) -> bool:
    """Whether this bwrap can mount a private overlay root over a shared lower layer.

    bwrap 0.11 added ``--overlay-src``/``--overlay``, but setuid installs reject
    them and old kernels lack the needed overlayfs features, so the answer is
    probed once per factory, not assumed from a version string. The probe overlays
    the host root — the same mechanics image machines use over a cached rootfs,
    with a real ``/bin/sh`` to run — and verifies both directions of the merge:
    the command reads a lower file and its write lands in the private upper on
    the host. A probe that cannot run at all means no overlay support: image
    machines fall back to cloning the cached rootfs.
    """
    with tempfile.TemporaryDirectory(prefix="shellbox-overlay-probe-") as probe:
        parent = Path(probe)
        upper = parent / "upper"
        work = parent / "work"
        upper.mkdir()
        work.mkdir()
        try:
            result = subprocess.run(
                [
                    str(bwrap),
                    *_image_user_namespace_argv(),
                    "--unshare-pid",
                    "--unshare-ipc",
                    "--unshare-uts",
                    "--die-with-parent",
                    "--overlay-src",
                    "/",
                    "--overlay",
                    str(upper),
                    str(work),
                    "/",
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "/bin/sh",
                    "-c",
                    "grep -q . /etc/passwd && echo probe > /etc/shellbox-overlay-probe",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and (upper / "etc/shellbox-overlay-probe").is_file()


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
) -> list[str]:
    """The bwrap invocation that runs the machine's keeper program over ``root``.

    The system directories are read-only, or, with ``layers``, overlaid by the machine's layer of each.
    The program runs without capabilities; as root, bwrap needs no user namespace for its own.
    ``--as-pid-1`` makes the payload the guest PID namespace's PID 1: the machine's lifecycle
    keeper must be PID 1, because grading quiesces kill every process outside their ancestry
    except PID 1, and a keeper below PID 1 dies with them, closing the machine mid-grading.
    The payload (``KEEPER_PAYLOAD``) is an init that keeps the sleeper ``sleep 2147483647``
    running as its child, for graders that spare machines by that exact argv, and reaps the
    guest's orphaned processes, which reparent to PID 1.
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


def _resource_limits() -> list[tuple[int, int]]:
    host_tasks = int(Path("/proc/loadavg").read_text().split()[3].split("/")[1])
    return [
        (resource.RLIMIT_NPROC, host_tasks + NPROC_HEADROOM),
        (resource.RLIMIT_FSIZE, FILE_SIZE_LIMIT),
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


async def _wait_for_pidfd(pidfd: int) -> None:
    loop = asyncio.get_running_loop()
    exited = asyncio.Event()
    loop.add_reader(pidfd, exited.set)
    try:
        await exited.wait()
    finally:
        loop.remove_reader(pidfd)


async def _reap_orphaned_init(pidfd: int) -> None:
    """Try to reap the adopted guest init within ``PROCESS_STOP_TIMEOUT``.

    Orphans reparent to the nearest subreaper or the container's PID 1, which is
    often this worker. Left unreaped, each init stays a zombie that pins its
    machine's removed cgroups and their per-CPU memory.
    """
    flags = os.WEXITED | os.WNOHANG
    try:
        if os.waitid(os.P_PIDFD, pidfd, flags) is not None:
            return
        async with asyncio.timeout(PROCESS_STOP_TIMEOUT):
            await _wait_for_pidfd(pidfd)
        os.waitid(os.P_PIDFD, pidfd, flags)
    except ChildProcessError:
        pass  # Another process reaps the init.
    except TimeoutError:
        logger.warning("Timed out waiting to reap orphaned guest init")


@dataclass(frozen=True)
class _InitIdentity:
    pid: int
    namespace: int
    pidfd: int
    directory: int


def _pidfd_exited(descriptor: int) -> bool:
    poller = select.poll()
    poller.register(descriptor, select.POLLIN)
    return bool(poller.poll(0))


class KeeperStartupError(SandboxUnavailable):
    """A keeper failed before readiness, with its launcher status and bounded stderr."""

    def __init__(self, detail: str, exit_code: int | None, stderr: bytes):
        self.exit_code = exit_code
        self.stderr = stderr
        diagnostic = stderr.decode(errors="replace").strip()
        super().__init__(f"{detail} (keeper exit={exit_code}): {diagnostic}")


def _pin_init(pid: int, namespace: int) -> _InitIdentity:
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
        return _InitIdentity(pid, namespace, descriptor, directory)
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory)
        raise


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

    # The admission cap this machine holds a slot from, released by ``_destroy``.
    _admission: "MachineAdmission | None" = None
    _admission_handle = None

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
        cgroup_pool: LocalCgroupPool | None = None,
        overlay_source: Path | None = None,
    ):
        self.spec = spec
        self.root = root
        self.layers = layers
        self.mounts = mounts
        self.image = image
        self.overlay_source = overlay_source
        # The host root's device: an overlay machine's pivoted root sits on a
        # different (anonymous) one, which its keeper-identity check relies on.
        self._host_root_device = os.stat("/").st_dev
        self._bundle = bundle
        self._cgroup_pool = cgroup_pool
        self._cgroup: MachineCgroup | None = None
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

    async def _start_keeper(self, peer: "LocalMachine | None" = None) -> None:
        if self._cgroup_pool is not None:
            self._cgroup = self._cgroup_pool.acquire(cpus=self.spec.cpus, memory_mb=self.spec.memory_mb)
            self._keeper_cgroup = self._cgroup.create_child()
        elif self.spec.cpus is not None or self.spec.memory_mb is not None:
            logger.warning(
                "Local CPU/memory limits cannot be applied without cgroup delegation (cpus=%s, memory_mb=%s)",
                self.spec.cpus,
                self.spec.memory_mb,
            )

        if self.image is None:
            arguments = _sandbox_argv(
                self._bwrap,
                root=self.root,
                layers=self.layers,
                mounts=self.mounts,
                network=self.spec.network if peer is None else NetworkPolicy.ALLOW,
            )
        else:
            arguments = [
                str(self._bwrap),
                *_image_user_namespace_argv(),
                "--unshare-ipc",
                "--unshare-pid",
                "--unshare-uts",
                "--unshare-cgroup-try",
                "--as-pid-1",
                "--new-session",
                "--die-with-parent",
                "--cap-drop",
                "ALL",
            ]
            if self.overlay_source is None:
                arguments += ["--bind", str(self.root), "/"]
            else:
                # The cached rootfs is the read-only lower layer; the machine's
                # private root directory holds its writes. Overlay needs the
                # work directory on the same filesystem as the writable upper.
                arguments += [
                    "--overlay-src",
                    str(self.overlay_source),
                    "--overlay",
                    str(self.root),
                    str(self.root.parent / "work"),
                    "/",
                ]
            arguments += [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/dev/shm",
            ]
            if peer is None and self.spec.network is NetworkPolicy.DENY:
                arguments.append("--unshare-net")
        # Non-root members need their own user namespace, including members
        # that inherit a peer's network namespace.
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
                # An unpinned init may be waiting at this barrier. Withhold its
                # start token and release the descriptors before cleanup.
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
        expected_root = self.root.stat()
        # A regular file retains diagnostics without waiting for EOF from an
        # orphaned init that still holds stderr at the external barrier.
        with tempfile.TemporaryFile() as information, tempfile.TemporaryFile() as diagnostic, ExitStack() as startup:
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
                    stderr=diagnostic,
                    start_new_session=True,
                )
            identity = None
            try:
                async with asyncio.timeout(PROBE_TIMEOUT):
                    try:
                        self._keeper_pidfd = os.pidfd_open(self._keeper.pid)
                    except ProcessLookupError:
                        # A fast exit can precede pidfd_open. Stderr is a file,
                        # so orphaned descendants cannot hold wait() open.
                        await self._keeper.wait()
                        raise
                    while True:
                        if _pidfd_exited(self._keeper_pidfd) or (identity is not None and _pidfd_exited(identity.pidfd)):
                            await self._keeper.wait()
                            raise SandboxUnavailable("Bubblewrap exited before keeper readiness")
                        # pread leaves the inherited writer's file offset alone.
                        payload = os.pread(information.fileno(), os.fstat(information.fileno()).st_size, 0)
                        if payload:
                            try:
                                status = json.loads(payload)
                                if identity is None:
                                    identity = _pin_init(status["child-pid"], status["pid-namespace"])
                                    self._init_pidfd = identity.pidfd
                                    startup.callback(os.close, identity.directory)
                                if (status["child-pid"], status["pid-namespace"]) != (identity.pid, identity.namespace):
                                    raise SandboxUnavailable("Bubblewrap startup init identity changed")
                                # info-fd precedes setup/pivot. Only the anchored
                                # proc directory of the pinned init may be used.
                                actual = os.stat("root", dir_fd=identity.directory)
                                if self.overlay_source is None:
                                    same_root = (actual.st_dev, actual.st_ino) == (
                                        expected_root.st_dev,
                                        expected_root.st_ino,
                                    )
                                else:
                                    marker = self.image.root_marker if self.image is not None else None
                                    same_root = (
                                        marker is not None
                                        and stat.S_ISREG(os.stat(f"root/{marker}", dir_fd=identity.directory).st_mode)
                                        and actual.st_dev != self._host_root_device
                                    )
                                expected_uid = 0 if self.image is not None else os.geteuid()
                                with os.fdopen(
                                    os.open("uid_map", os.O_RDONLY | os.O_CLOEXEC, dir_fd=identity.directory)
                                ) as mapping:
                                    final_user = any(int(row.split()[0]) == expected_uid for row in mapping)
                                if final_user and same_root:
                                    with ExitStack() as captured:
                                        descriptors = []
                                        for namespace in ("user", "net", "ipc", "uts", "mnt", "pid", "cgroup"):
                                            descriptor = os.open(
                                                f"ns/{namespace}", os.O_RDONLY | os.O_CLOEXEC, dir_fd=identity.directory
                                            )
                                            captured.callback(os.close, descriptor)
                                            descriptors.append(descriptor)
                                            expected_inode = status.get(f"{namespace}-namespace")
                                            if (
                                                expected_inode is not None
                                                and os.fstat(descriptor).st_ino != expected_inode
                                            ):
                                                raise SandboxUnavailable("Bubblewrap startup namespace identity changed")
                                        root = os.open(
                                            "root",
                                            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
                                            dir_fd=identity.directory,
                                        )
                                        captured.callback(os.close, root)
                                        owner = fcntl.ioctl(descriptors[4], NS_GET_USERNS)
                                        captured.callback(os.close, owner)
                                        os.set_inheritable(owner, False)
                                        if _pidfd_exited(identity.pidfd):
                                            await self._keeper.wait()
                                            raise SandboxUnavailable("Bubblewrap init exited while pinning readiness")
                                        self._root_fd = root
                                        self._owned_namespaces = (owner, *descriptors)
                                        self._namespaces = (*prefix, owner, *descriptors[1:], descriptors[0])
                                        self._network_namespaces = (*prefix, owner, descriptors[1])
                                        captured.pop_all()
                                    break
                            except json.JSONDecodeError:
                                pass  # bwrap can still be writing its status document.
                            except (FileNotFoundError, ProcessLookupError) as error:
                                if identity is None or _pidfd_exited(identity.pidfd):
                                    await self._keeper.wait()
                                    raise SandboxUnavailable(
                                        "Bubblewrap init disappeared before keeper readiness"
                                    ) from error
                                # Retry unavailable proc state only while this
                                # exact pinned init is still alive.
                        await asyncio.sleep(0.01)
                    os.write(block_write, b"1")
                    assert self._keeper.stdin is not None
                    self._keeper.stdin.write(b"shellbox-ready\n")
                    await self._keeper.stdin.drain()
                    self._keeper.stdin.close()
            except TimeoutError:
                raise
            except (OSError, SandboxUnavailable) as error:
                size = os.fstat(diagnostic.fileno()).st_size
                stderr = os.pread(diagnostic.fileno(), KEEPER_DIAGNOSTIC_BYTES, max(0, size - KEEPER_DIAGNOSTIC_BYTES))
                raise KeeperStartupError(str(error), self._keeper.returncode, stderr) from error

    async def _watch_keeper(self, descriptor: int) -> None:
        # Pin the watched identity independently of the descriptors cleanup owns.
        try:
            await _wait_for_pidfd(descriptor)
        finally:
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
            group = self._new_command_cgroup()
            config["cgroup"] = None if group is None else str(group.path / "cgroup.procs")
            # Keep all private descriptors alive until asyncio returns the child
            # handle. The launcher closes them before executing guest code.
            try:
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
                        pass_fds=(configuration.fileno(), self._root_fd, *dict.fromkeys(self._namespaces)),
                        env=CONTROL_ENVIRONMENT,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        start_new_session=True,
                    )
            except BaseException:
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

            session = SubprocessSession(process, stop=stop, stderr_limit=command.output_limit_bytes)
            self._sessions.add(session)
            return session

        return await acquire_owned(asyncio.create_task(acquire()))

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
            "limits": _resource_limits(),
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
            if group.close_if_empty():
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
        self._check_open()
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
            tempfile.TemporaryFile() as stdout_file,
            tempfile.TemporaryFile() as stderr_file,
            tempfile.TemporaryFile() as stdin_file,
        ):
            config["status"] = status_write
            # Reports are written before the launcher exits. A nonblocking read
            # cannot be held open by a process that inherited another pipe end.
            os.set_blocking(status_read, False)
            stdin_file.write(command.stdin)
            stdin_file.seek(0)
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
                    pass_fds=(configuration.fileno(), status_write, self._root_fd, *dict.fromkeys(self._namespaces)),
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

    async def _reap_guest_init(self) -> None:
        if self._init_pidfd is None:
            return
        assert self._keeper is not None
        try:
            signal.pidfd_send_signal(self._init_pidfd, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            async with asyncio.timeout(PROCESS_STOP_TIMEOUT):
                await self._keeper.wait()
        except TimeoutError:
            logger.warning("Timed out waiting for the guest launcher to reap init; forcing cleanup")

    async def _destroy(self) -> None:
        try:
            await self._destroy_resources()
        finally:
            # The admission slot must free even when teardown itself fails partway:
            # a leaked slot would starve the node of machine budget until process death.
            admission, handle = self._admission, self._admission_handle
            self._admission = self._admission_handle = None
            if admission is not None and handle is not None:
                admission.release(handle)

    async def _destroy_resources(self) -> None:
        await asyncio.gather(*(scope.terminate() for scope in tuple(self._scopes)))
        # Killing the launcher with the cgroup can orphan init before bwrap reaps it.
        await self._reap_guest_init()
        if self._cgroup is not None:
            self._cgroup.kill_processes()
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
        # Forced teardown can orphan init to this worker. Reap it before
        # releasing its cgroup for reuse.
        if self._init_pidfd is not None:
            try:
                await _reap_orphaned_init(self._init_pidfd)
            finally:
                os.close(self._init_pidfd)
        if self._cgroup is not None:
            await asyncio.gather(*(group.close() for group in tuple(self._command_cgroups)))
            if self._keeper_cgroup is not None:
                await self._keeper_cgroup.close()
            await self._cgroup.close()
        if self._keeper_pidfd is not None:
            os.close(self._keeper_pidfd)
        # Prefix descriptors belong to the first member and are closed by it.
        for descriptor in self._owned_namespaces:
            os.close(descriptor)
        if self._root_fd is not None:
            os.close(self._root_fd)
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


def _check_spec(spec: MachineSpec) -> HostImage | PackageSpec | PreparedImage | RegistryImage:
    if not isinstance(spec.source, (HostImage, PackageSpec, PreparedImage, RegistryImage)):
        raise UnsupportedMachineSpec(
            "The local backend requires HostImage, PackageSpec, or a prepared/pinned OCI image, "
            f"not {type(spec.source).__name__}"
        )
    if spec.storage_mb is not None or spec.gpus:
        raise UnsupportedMachineSpec("The local backend does not provide disk quotas or GPU allocations")
    if spec.memory_mb is not None and spec.memory_mb <= 0:
        raise ValueError("Local memory_mb must be positive")
    if (
        isinstance(spec.source, RegistryImage)
        and re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", spec.source.reference) is None
    ):
        raise UnsupportedMachineSpec("Local registry images must be pinned by sha256 digest")
    return spec.source


def check_local_environment(
    requirements: ExecutionRequirements, spec: MachineSpec, *, cgroup_parent: Path | None = None
) -> None:
    """Check local execution support without acquiring a bubblewrap sandbox."""
    source = _check_spec(spec)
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


def admission_limit(
    node_memory_mb: int | None,
    per_machine_mb: int | None,
    headroom_fraction: float = 0.5,
) -> int | None:
    """The concurrent local-machine cap for a node, or ``None`` when it cannot be sized.

    The cap divides the share of node memory left after ``headroom_fraction`` (kept for the
    trainer itself) by one machine's reservation, and never falls below one machine: a node
    that cannot fit even one machine is a launch-time error, not a runtime stall.
    """
    if node_memory_mb is None or not per_machine_mb or per_machine_mb <= 0:
        return None
    return max(1, int(node_memory_mb * headroom_fraction) // int(per_machine_mb))


def local_admission_pools(
    limit: int | None, package_slots: int | None, directory: Path
) -> tuple["MachineAdmission", "MachineAdmission"]:
    """Return image and package pools whose combined capacity fits the node budget."""
    if package_slots is None:
        admission = MachineAdmission(limit, directory)
        return admission, admission
    if limit is None or not 0 < package_slots < limit:
        raise ValueError("Partitioned local admission requires positive image and package shares within the node cap")
    return (
        MachineAdmission(limit - package_slots, directory, slot_prefix="admission-image-"),
        MachineAdmission(package_slots, directory, slot_prefix="admission-package-"),
    )


class MachineAdmission:
    """Bound concurrent local machines so starts queue instead of overcommitting node memory.

    The rollout workers that share a local backend run as separate Ray processes, so the cap
    must hold across processes. Slots are therefore kernel-held file locks: one exclusive
    ``flock`` per slot file, released automatically when its holder dies — an OOM-killed
    worker frees its slots without any cleanup path running.

    Acquisition is asynchronous and threadless: each sweep takes every slot with
    ``LOCK_EX | LOCK_NB`` and a short backoff separates sweeps, so any freed slot goes to
    some waiter — not only the one file a blocking wait would have queued the world on — and
    a cancelled acquire holds nothing, because the wait is an ``asyncio.sleep`` that takes
    no lock. ``release`` is two immediate syscalls, safe on the event loop, so teardown
    never queues behind a busy executor. When a slot is granted, ``_create_admitted``
    resolves the running task's ``queue_released`` future, so callers that bound startup
    work (rolloutengine's startup budget) exclude the queue wait from it.

    The cap is advisory headroom, not a reservation: the local backend cannot reserve memory,
    so admission only prevents the startup-storm pattern where many in-flight sandboxes
    accumulate faster than timeouts and cleanup reclaim them. A ``None`` limit disables
    admission entirely.
    """

    SLOT_PREFIX = "admission-"
    POLL_DELAY = 0.01
    """The first backoff between full slot sweeps while waiting for a slot."""
    MAX_POLL_DELAY = 0.2
    """The backoff ceiling between sweeps; a freed slot waits at most this long."""

    def __init__(self, limit: int | None, directory: Path, *, slot_prefix: str = SLOT_PREFIX):
        if limit is not None and limit <= 0:
            raise ValueError("The concurrent local-machine limit must be positive")
        self.limit = limit
        self.directory = directory
        self.slot_prefix = slot_prefix
        if limit is not None:
            # The slot files' directory is the image cache, which a first pull creates;
            # admission must not depend on a pull having already happened.
            directory.mkdir(parents=True, exist_ok=True)

    def slots(self) -> list[Path]:
        """The slot lock files for this admission limit."""
        if self.limit is None:
            return []
        return [self.directory / f"{self.slot_prefix}{index}.lock" for index in range(self.limit)]

    async def acquire(self):
        """Take one admission slot, waiting asynchronously until a slot frees; None disables admission.

        The returned handle owns the slot: callers close it (directly or via ``release``) to free
        the slot, and the kernel drops the lock if the holder process dies. Cancellation is
        safe by construction — a cancelled waiter is asleep between sweeps, holding no lock,
        so every slot is exactly as it found it.
        """
        if self.limit is None:
            return None
        delay = self.POLL_DELAY
        while True:
            for slot in self.slots():
                handle = open(slot, "a+b")  # noqa: SIM115 - the slot handle outlives this acquire call
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return handle
                except OSError as error:
                    handle.close()
                    if error.errno != errno.EWOULDBLOCK:
                        raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, self.MAX_POLL_DELAY)

    def release(self, handle) -> None:
        """Free a slot taken by ``acquire``; its holder's death also frees it via the kernel."""
        if handle is None:
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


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
    ``cgroup_parent`` overrides discovery. ``max_idle_cgroups`` bounds retained empty machine cgroups
    per factory. Use zero for factories scoped to a single trial. Disk quotas remain unsupported.

    ``bwrap`` names the executable to use. By default the factory takes the first of the bundled bwrap
    and any bwrap on ``PATH`` that can build a sandbox on this host, and raises ``SandboxUnavailable``
    when none can.

    Prepared images use private rootless umoci bundles, without host program mounts. Registry inputs
    must be digest pinned. Only numeric root image users are supported. ``ttl`` bounds the lifetime of
    a task. With delegated cgroups, command interruption preserves the task;
    without delegation it closes every container in the task.
    """

    backend: Backend = Backend.LOCAL
    # Rollout callers read this to wait out the node's admission queue without
    # spending the startup budget on it; see rolloutengine's machine acquisition.
    queues_starts = True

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
        max_idle_cgroups: int = MAX_IDLE_CGROUPS,
        max_concurrent_machines: int | None = None,
        package_machine_slots: int | None = None,
        reflink_required: bool = False,
    ):
        if ttl is not None and ttl <= 0:
            raise ValueError("Local machine TTL must be positive")
        if max_idle_cgroups < 0:
            raise ValueError("The idle cgroup limit must be nonnegative")
        self.ttl = ttl
        self.cgroup_parent = delegated_cgroup_parent() if cgroup_parent is None else cgroup_parent.resolve()
        if self.cgroup_parent is not None:
            check_cgroup_parent(self.cgroup_parent)
        self._cgroup_pool = (
            LocalCgroupPool(self.cgroup_parent, max_idle_cgroups) if self.cgroup_parent is not None else None
        )
        self.image_cache = process_image_cache(image_cache or Path.home() / IMAGE_CACHE_HOME_SUBDIR, authfile, policy)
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
        self.image_admission, self.admission = local_admission_pools(
            max_concurrent_machines, package_machine_slots, self.image_cache.directory
        )
        self.unpack_cache = self.image_cache.directory / UNPACK_CACHE_SUBDIR
        self._bundle_parent = image_bundle_parent(self.image_cache.directory)
        self._overlay_supported = _probe_overlay_support(self.bwrap)
        self._reflink_supported = reflink_supported(self.unpack_cache, self._bundle_parent)
        if reflink_required and not self._overlay_supported and not self._reflink_supported:
            # Fail closed at construction, the same gate unsupported hosts use:
            # every start would silently pay a full multi-GiB rootfs copy.
            raise SandboxUnavailable(
                "Prepared local images require reflink clones or overlay support:"
                f" cloning {self.unpack_cache} to {self._bundle_parent} would be a full copy"
            )

    @property
    def overlay_supported(self) -> bool:
        """Whether image machines start as private overlays of the cached rootfs.

        False means each start clones the cached rootfs instead: the same
        private writable root at a per-start disk cost.
        """
        return self._overlay_supported

    @property
    def bundle_parent(self) -> Path:
        """The directory image-machine clone roots are created under.

        Beside the cached rootfs trees when the probe passes (clones reflink),
        the OS temp root otherwise.
        """
        return self._bundle_parent

    @property
    def reflink_supported(self) -> bool:
        """Whether image-machine clones from the cached rootfs can reflink.

        False means every start pays a full copy of the multi-GiB rootfs. Probed
        once at factory construction, in the real cache-to-bundle direction.
        """
        return self._reflink_supported

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        check_local_environment(requirements, spec, cgroup_parent=self.cgroup_parent)

    async def create(self, spec: MachineSpec) -> LocalMachine:
        task = await self.create_task(single_container_task(spec))
        return cast(LocalMachine, task.primary)

    async def create_task(self, spec: TaskSpec) -> Task:
        """Start named containers with private filesystems and one network."""
        for container in spec.containers:
            _check_spec(container.machine)
        if len(spec.containers) > 1 and spec.network is not NetworkPolicy.DENY:
            raise UnsupportedMachineSpec("Local multi-container tasks require denied external networking")
        if any(re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", container.name) is None for container in spec.containers):
            raise UnsupportedMachineSpec("Local container names must match [a-z][a-z0-9_-]{0,62}")
        primary = spec.primary_container
        if primary.entrypoint is not None or primary.arguments is not None:
            raise UnsupportedMachineSpec("The local task's primary container does not support startup overrides")
        members: list[LocalMachine] = []
        monitors: list[asyncio.Task[Result]] = []
        expiry: asyncio.Task[None] | None = None
        closing_tasks: set[asyncio.Task[None]] = set()

        async def close() -> None:
            if expiry is not None:
                expiry.cancel()
            await asyncio.gather(*(member._close_local() for member in members))
            for monitor in monitors:
                if not monitor.done():
                    monitor.cancel()
            await asyncio.gather(*monitors, return_exceptions=True)

        try:
            aliases = "127.0.0.1 localhost " + " ".join(container.name for container in spec.containers) + "\n"
            primary_machine = await self._create_admitted(primary.machine, aliases=aliases)
            members.append(primary_machine)
            containers = {primary.name: primary_machine}
            for container in spec.containers:
                if container.name == primary.name:
                    continue
                member = await self._create_admitted(container.machine, peer=primary_machine, aliases=aliases)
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

    async def _create_admitted(
        self,
        spec: MachineSpec,
        peer: LocalMachine | None = None,
        aliases: str | None = None,
    ) -> LocalMachine:
        """Create one machine under the admission cap, so starts queue at the node boundary.

        The slot spans the machine's lifetime and is released by ``_destroy``, so the cap
        counts live machines, not just in-flight creations. The wait is asynchronous and
        threadless, so a queued start never stalls other rollouts on this worker. When the
        slot is granted, the running task's ``queue_released`` future is resolved: callers
        that bound startup work (rolloutengine's startup budget) exclude the queue wait
        by awaiting it.
        """
        admission = self.image_admission if isinstance(spec.source, PreparedImage | RegistryImage) else self.admission
        handle = await admission.acquire()
        task = asyncio.current_task()
        if task is not None:
            # Tell callers timing startup work (rolloutengine's startup budget)
            # that the queue wait is over: they exclude everything before this
            # marker. A missing marker means the caller does not time the wait.
            released = getattr(task, "queue_released", None)
            if released is not None and not released.done():
                released.set_result(None)
        try:
            machine = await self._create(spec, peer=peer, aliases=aliases)
        except BaseException:
            admission.release(handle)
            raise
        machine._admission = admission
        machine._admission_handle = handle
        return machine

    async def _create(
        self,
        spec: MachineSpec,
        peer: LocalMachine | None = None,
        aliases: str | None = None,
    ) -> LocalMachine:
        source = _check_spec(spec)
        if isinstance(source, (PreparedImage, RegistryImage)):
            return await self._create_image(spec, source, peer, aliases)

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
        root, layers = _machine_directories(None if overlaid_workdir else workdir, copy_on_write=copy_on_write)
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
            cgroup_pool=self._cgroup_pool,
        )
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
    ) -> LocalMachine:
        if self.read_only or self.bin_dirs or self.system_directories is not SystemDirectories.READ_ONLY:
            raise UnsupportedMachineSpec("Prepared local images cannot use host program mounts or overlays")
        prepared = (
            source if isinstance(source, PreparedImage) else await asyncio.to_thread(self.image_cache.prepare, source)
        )
        cached = await asyncio.to_thread(unpack_cached_rootfs, prepared, self.unpack_cache, self.umoci)
        if cached.user not in (None, "", "0", "0:0"):
            raise UnsupportedMachineSpec("Prepared local images currently support only root USER")
        parent = Path(tempfile.mkdtemp(prefix="shellbox-image-", dir=self._bundle_parent))
        machine = None
        # The clone runs off-thread; a cancelled creation still owns its target
        # and must reclaim it only after the copy itself has stopped.
        cloning: asyncio.Task[Path] | None = None
        try:
            if self._overlay_supported:
                # A private empty upper directory and its work directory: bwrap
                # overlays the cached read-only rootfs under the machine's writes.
                root = parent / "root"
                root.mkdir()
                (parent / "work").mkdir()
            else:
                cloning = asyncio.create_task(asyncio.to_thread(clone_rootfs, cached.root, parent / "root"))
                root = await cloning
            effective = replace(spec, workdir=spec.workdir or cached.workdir)
            machine = LocalMachine(
                effective,
                bwrap=self.bwrap,
                root=root,
                layers=None,
                mounts=(),
                environment={"PATH": DEFAULT_PATH, "HOME": "/root", **cached.environment},
                image=cached,
                bundle=parent,
                cgroup_pool=self._cgroup_pool,
                overlay_source=cached.root if self._overlay_supported else None,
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
            # A cancelled clone still writes its target. Reclaim it after the
            # clone itself has stopped.
            async def cleanup() -> None:
                if cloning is not None and not cloning.done():
                    try:
                        await cloning
                    except BaseException:
                        pass  # The clone failed or was cancelled; the target is still ours.
                if machine is not None:
                    await machine._close_local()
                else:
                    await asyncio.to_thread(_remove, parent)

            try:
                await finish_owned(own_cleanup(cleanup()))
            except BaseException as cleanup_error:
                if cleanup_error is not error:
                    error.add_note(f"Local image cleanup failed ({type(cleanup_error).__name__})")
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


def _machine_directories(workdir: PurePosixPath | None, *, copy_on_write: bool) -> tuple[Path, Path | None]:
    """A new machine's root, with ``workdir`` made in it, and its layers when its system directories are overlaid."""
    root = Path(tempfile.mkdtemp(prefix="shellbox-local-"))
    layers = None
    try:
        _prepare_root(root, workdir)
        if copy_on_write:
            layers = Path(tempfile.mkdtemp(prefix="shellbox-layers-"))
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
