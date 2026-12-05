# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Persistent launcher behavior at the namespace and exec boundaries."""

import asyncio
import os
import select
import signal
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from shellbox.backends.local import machine as local
from shellbox.backends.local.images import image_process_defaults
from shellbox.machine import Command, HostImage, MachineSpec

# Inject a failing kernel boundary in the separately executed launcher. Keeper
# creation needs no setns; entering the already-created machine does.
DENIED_NAMESPACE_ENTRY = """
import os
def denied_setns(descriptor, flags):
    raise PermissionError(1, "x" * 65536)
os.setns = denied_setns
"""


@pytest.fixture
def factory() -> local.LocalMachineFactory:
    try:
        return local.LocalMachineFactory()
    except local.SandboxUnavailable as error:
        pytest.skip(str(error))


def test_factory_rejects_namespace_entry_failure_and_removes_probe_files(factory, monkeypatch, tmp_path):
    original_mkdtemp = tempfile.mkdtemp

    def probe_directory(*args, **kwargs):
        return original_mkdtemp(*args, **{**kwargs, "dir": tmp_path})

    monkeypatch.setattr(tempfile, "mkdtemp", probe_directory)
    monkeypatch.setattr(local, "LAUNCH_SOURCE", DENIED_NAMESPACE_ENTRY + local.LAUNCH_SOURCE)
    with pytest.raises(local.SandboxUnavailable):
        local.LocalMachineFactory(bwrap=factory.bwrap)
    assert list(tmp_path.iterdir()) == []


def test_factory_reports_keeper_exec_failure(factory, tmp_path):
    wrapper = tmp_path / "bwrap"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "arguments = ['/shellbox-missing-shell' if arg == '/bin/sh' else arg for arg in sys.argv[1:]]\n"
        f"os.execv({str(factory.bwrap)!r}, [{str(factory.bwrap)!r}, *arguments])\n"
    )
    wrapper.chmod(0o755)
    with pytest.raises(local.SandboxUnavailable, match="shellbox-missing-shell"):
        local.LocalMachineFactory(bwrap=wrapper)


def test_namespace_setup_failure_is_infrastructure_error_and_machine_remains_usable(factory, monkeypatch):
    async def check():
        machine = await factory.create(MachineSpec(HostImage(), workdir="/"))
        try:
            with monkeypatch.context() as patch:
                patch.setattr(local, "LAUNCH_SOURCE", DENIED_NAMESPACE_ENTRY + local.LAUNCH_SOURCE)
                with pytest.raises(RuntimeError):
                    await machine.run(Command(("true",), timeout=5))
            result = await machine.run(Command(("/bin/sh", "-c", "exit 1")))
            assert result.exit_code == 1
        finally:
            await machine.close()

    asyncio.run(check())


def test_guest_exec_inherits_no_private_launcher_descriptors(factory):
    async def check():
        machine = await factory.create(MachineSpec(HostImage(), workdir="/"))
        try:
            # Globbing can list its own directory FD before closing it. Check
            # each proc symlink after expansion to count only still-open FDs.
            result = await machine.run(
                Command(
                    (
                        "/bin/sh",
                        "-c",
                        'for fd in /proc/$$/fd/*; do test ! -L "$fd" || printf "%s\\n" "${fd##*/}"; done',
                    )
                )
            )
            assert result.exit_code == 0
            assert set(result.stdout.splitlines()) == {b"0", b"1", b"2"}
        finally:
            await machine.close()

    asyncio.run(check())


def test_process_session_keeps_pipes_without_exposing_private_descriptors(factory):
    async def check():
        machine = await factory.create(MachineSpec(HostImage(), workdir="/"))
        session = await machine.open_process(
            Command(
                (
                    "/bin/sh",
                    "-c",
                    'for fd in /proc/$$/fd/*; do test ! -L "$fd" || printf "%s " "${fd##*/}"; done; '
                    'printf "\\n"; while IFS= read -r line; do printf "reply:%s\\n" "$line"; done',
                )
            )
        )
        try:
            async with asyncio.timeout(5):
                descriptors = bytearray()
                while not descriptors.endswith(b"\n"):
                    descriptors.extend(await session.read(1))
                assert set(bytes(descriptors).split()) == {b"0", b"1", b"2"}
                for value in (b"first", b"second"):
                    await session.write(value + b"\n")
                    response = bytearray()
                    while not response.endswith(b"\n"):
                        response.extend(await session.read(1))
                    assert response == b"reply:" + value + b"\n"
            assert (await machine.run(Command(("true",), timeout=5))).exit_code == 0
        finally:
            await session.close()
            await machine.close()
        assert await session.wait() != 0

    asyncio.run(check())


def test_cancelled_process_acquisition_reclaims_child_after_repeated_cancellation(factory, monkeypatch):
    create_process = asyncio.create_subprocess_exec

    async def check():
        machine = await factory.create(MachineSpec(HostImage(), workdir="/"))
        acquired, release = asyncio.Event(), asyncio.Event()
        processes = []

        async def held_process(*args, **kwargs):
            process = await create_process(*args, **kwargs)
            processes.append(process)
            acquired.set()
            await release.wait()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", held_process)
        acquisition = asyncio.create_task(machine.open_process(Command(("/bin/sh", "-c", "read line"))))
        try:
            await asyncio.wait_for(acquired.wait(), 5)
            acquisition.cancel("original cancellation")
            # Enter the acquisition's teardown before delivering cancellation again.
            await asyncio.sleep(0)
            acquisition.cancel("second cancellation")
            await asyncio.sleep(0)
            assert not acquisition.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await asyncio.wait_for(acquisition, 5)
            assert caught.value.args == ("original cancellation",)
            assert processes[0].returncode is not None
        finally:
            release.set()
            await asyncio.gather(acquisition, return_exceptions=True)
            await machine.close()

    asyncio.run(check())


def test_commands_join_the_keeper_cgroup_namespace(factory):
    async def check():
        machine = await factory.create(MachineSpec(HostImage(), workdir="/"))
        try:
            result = await machine.run(
                Command(("/bin/sh", "-c", "readlink /proc/self/ns/cgroup; readlink /proc/1/ns/cgroup"))
            )
            assert result.exit_code == 0
            command, keeper = result.stdout.splitlines()
            assert command == keeper
        finally:
            await machine.close()

    asyncio.run(check())


def test_cancelled_startup_reclaims_an_init_at_the_external_barrier_after_launcher_exit(factory, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    create_subprocess = asyncio.create_subprocess_exec

    async def check():
        spawned, release = asyncio.Event(), asyncio.Event()
        processes = []
        init_descriptors = []

        async def hold_real_process(*args, **kwargs):
            process = await create_subprocess(*args, **kwargs)
            processes.append(process)
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
            # Reproduce the observed external-barrier deadlock after namespace
            # setup, before the caller has received the subprocess handle.
            async with asyncio.timeout(5):
                while True:
                    pids = children.read_text().split()
                    if pids:
                        [pid] = pids
                        wait = Path(f"/proc/{pid}/wchan").read_text().strip()
                        if wait in {"anon_pipe_read", "pipe_read"}:
                            break
                    await asyncio.sleep(0)
            init_descriptors.append(os.pidfd_open(int(pid)))
            spawned.set()
            await release.wait()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", hold_real_process)
        creation = asyncio.create_task(factory.create(MachineSpec(HostImage(), workdir="/")))
        try:
            await asyncio.wait_for(spawned.wait(), 5)
            creation.cancel()
            # Let startup handle cancellation before the subprocess boundary returns.
            await asyncio.sleep(0)
            processes[0].kill()
            async with asyncio.timeout(5):
                while processes[0].returncode is None:
                    await asyncio.sleep(0)
            release.set()
            done, _ = await asyncio.wait((creation,), timeout=5)
            assert creation in done
            # The already-reaped launcher cannot supply its pidfd to allocation.
            with pytest.raises(local.KeeperStartupError) as caught:
                await creation
            assert isinstance(caught.value.__cause__, ProcessLookupError)
            assert caught.value.exit_code == -signal.SIGKILL
            poller = select.poll()
            poller.register(init_descriptors[0], select.POLLIN)
            assert await asyncio.to_thread(poller.poll, 5000)
            assert not tuple(tmp_path.iterdir())
        finally:
            release.set()
            for descriptor in init_descriptors:
                try:
                    signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.close(descriptor)
            await asyncio.gather(creation, return_exceptions=True)

    asyncio.run(check())


@pytest.fixture
def keeper_boundary(monkeypatch, tmp_path):
    """Real subprocesses and proc-like files with the Linux syscall boundary supplied on macOS."""
    proc = tmp_path / "proc"
    (proc / "ns").mkdir(parents=True)
    for name in ("user", "net", "ipc", "uts", "mnt", "pid", "cgroup"):
        (proc / "ns" / name).write_text(name)
    (proc / "uid_map").write_text(f"{os.geteuid()} {os.geteuid()} 1\n")
    root = tmp_path / "guest"
    root.mkdir()
    accepted = tmp_path / "accepted"
    source = tmp_path / "bwrap"
    source.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, sys\n"
        f"proc={str(proc)!r}; accepted={str(accepted)!r}\n"
        "args=sys.argv[1:]\n"
        "if os.path.exists(proc+'/root-caller') and '--unshare-user' in args:\n"
        " os.write(2,b'proc mount denied: EPERM\\n'); sys.exit(1)\n"
        "if os.path.exists(proc+'/nonroot-caller'):\n"
        " if '--unshare-user' not in args or '--uid' not in args or '--gid' not in args: sys.exit(43)\n"
        " if args[args.index('--uid')+1]!='0' or args[args.index('--gid')+1]!='0': sys.exit(44)\n"
        "if '--info-fd' not in args:\n"
        " upper=args[args.index('--overlay')+1]\n"
        " os.makedirs(upper+'/etc'); open(upper+'/etc/shellbox-overlay-probe','w').write('probe'); sys.exit(0)\n"
        "information=int(args[args.index('--info-fd')+1])\n"
        "barrier=int(args[args.index('--block-fd')+1])\n"
        "inode=os.stat(proc+'/ns/pid').st_ino\n"
        "if os.path.exists(proc+'/replace-namespace'):\n"
        " os.rename(proc+'/ns/pid',proc+'/ns/previous-pid')\n"
        " open(proc+'/ns/pid','w').close()\n"
        "def fail(*args):\n"
        " os.write(2,b'x'*32768+b'namespace setup failed\\n'); sys.exit(37)\n"
        "signal.signal(signal.SIGUSR1,fail)\n"
        "os.write(information,json.dumps({'child-pid':os.getpid(),'pid-namespace':inode}).encode())\n"
        "os.close(information)\n"
        "if os.path.exists(proc+'/fail'): fail()\n"
        "os.read(barrier,1)\n"
        "if sys.stdin.readline().strip()!='shellbox-ready': sys.exit(41)\n"
        "open(accepted,'w').write('ready')\n"
        "sys.stdin.read()\n"
    )
    source.chmod(0o755)
    # Keep the actual exec and inherited-FD protocol; replace Linux namespace
    # entry, which is exercised separately by the existing native tests.
    monkeypatch.setattr(
        local,
        "LAUNCH_SOURCE",
        ("import json,os,sys; c=json.load(os.fdopen(int(sys.argv[1]))); " "os.execv(c['program'][0],c['program'])"),
    )
    opened = asyncio.Event()
    processes = []
    descriptors = []
    monitor_tasks = []
    pidfds = {}
    create = asyncio.create_subprocess_exec
    original_open, original_stat = os.open, os.stat
    machine_os = SimpleNamespace(**vars(os))
    monkeypatch.setattr(local, "os", machine_os)

    async def create_process(*args, **kwargs):
        process = await create(*args, **kwargs)
        processes.append(process)
        return process

    def pidfd_open(pid):
        process = next(p for p in processes if p.pid == pid)
        read, write = os.pipe()
        descriptors.extend((read, write))
        pidfds[read] = process

        async def notify_exit():
            await process.wait()
            os.write(write, b"x")

        monitor_tasks.append(asyncio.create_task(notify_exit()))
        return os.dup(read)

    def send_signal(descriptor, signum):
        # dup() retains the same pipe inode; locate its process without depending
        # on which descriptor number startup owns.
        inode = os.fstat(descriptor).st_ino
        process = next(p for fd, p in pidfds.items() if os.fstat(fd).st_ino == inode)
        process.send_signal(signum)

    def open_proc(path, flags, *args, **kwargs):
        if str(path).startswith("/proc/") and str(path).count("/") == 2:
            path = proc
        return original_open(path, flags, *args, **kwargs)

    def stat_proc(path, *args, **kwargs):
        if path == "root" and kwargs.get("dir_fd") is not None:
            opened.set()
        return original_stat(path, *args, **kwargs)

    def waitid(*args):
        raise ChildProcessError  # asyncio already owns/reaps this real child.

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(machine_os, "pidfd_open", pidfd_open, raising=False)
    monkeypatch.setattr(machine_os, "open", open_proc)
    monkeypatch.setattr(machine_os, "stat", stat_proc)
    monkeypatch.setattr(machine_os, "waitid", waitid, raising=False)
    monkeypatch.setattr(machine_os, "P_PIDFD", 3, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", send_signal, raising=False)
    monkeypatch.setattr(local.fcntl, "ioctl", lambda *args: original_open(proc / "ns/user", os.O_RDONLY))
    machine = local.LocalMachine(
        MachineSpec(HostImage()),
        bwrap=source,
        root=root,
        layers=None,
        mounts=(),
        environment={"PATH": os.environ.get("PATH", "")},
    )
    yield machine, proc, root, accepted, opened, processes, monitor_tasks
    for descriptor in descriptors:
        os.close(descriptor)


@pytest.mark.asyncio
async def test_keeper_waits_for_live_init_readiness_before_releasing_barrier(keeper_boundary):
    machine, proc, root, accepted, opened, processes, monitors = keeper_boundary
    pending = asyncio.create_task(machine._start_keeper())
    try:
        await asyncio.wait_for(opened.wait(), 5)
        assert not pending.done()
        assert not accepted.exists()
        (proc / "root").symlink_to(root, target_is_directory=True)
        await asyncio.wait_for(pending, 5)
        # A real child receives the start token only after readiness succeeds.
        await asyncio.gather(*(p.wait() for p in processes))
        assert accepted.read_text() == "ready"
    finally:
        await machine.close()
        await asyncio.gather(*monitors)


@pytest.mark.parametrize("failure", ["fail", "fail-after-probe", "replace-namespace"])
@pytest.mark.asyncio
async def test_keeper_early_failure_reports_diagnostics_without_releasing_barrier(keeper_boundary, failure):
    machine, proc, _root, accepted, opened, processes, monitors = keeper_boundary
    if failure != "fail-after-probe":
        (proc / failure).touch()
    pending = asyncio.create_task(machine._start_keeper())
    try:
        if failure == "fail-after-probe":
            await asyncio.wait_for(opened.wait(), 5)
            processes[0].send_signal(signal.SIGUSR1)
        with pytest.raises(local.KeeperStartupError) as caught:
            await asyncio.wait_for(pending, 5)
        assert not accepted.exists()
        if failure != "replace-namespace":
            assert caught.value.exit_code == 37
            assert caught.value.stderr.endswith(b"namespace setup failed\n")
            assert len(caught.value.stderr) <= local.KEEPER_DIAGNOSTIC_BYTES
        else:
            assert isinstance(caught.value.__cause__, local.SandboxUnavailable)
    finally:
        await machine.close()
        await asyncio.gather(*monitors)


@pytest.mark.asyncio
async def test_keeper_unready_live_init_keeps_the_existing_startup_deadline(keeper_boundary, monkeypatch):
    machine, _proc, _root, accepted, opened, processes, monitors = keeper_boundary
    original_timeout = asyncio.timeout
    deadline = None

    def controlled_timeout(delay):
        nonlocal deadline
        if delay == local.PROBE_TIMEOUT:
            deadline = original_timeout(None)
            return deadline
        return original_timeout(delay)

    monkeypatch.setattr(local.asyncio, "timeout", controlled_timeout)
    pending = asyncio.create_task(machine._start_keeper())
    try:
        await asyncio.wait_for(opened.wait(), 5)
        assert deadline is not None
        deadline.reschedule(asyncio.get_running_loop().time())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(pending, 5)
        assert not accepted.exists()
        assert all(p.returncode is not None for p in processes)
    finally:
        await machine.close()
        await asyncio.gather(*monitors)


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["etc", "bin"])
async def test_overlay_keeper_accepts_image_directory_only_after_root_pivot(
    keeper_boundary, monkeypatch, oci_image, marker
):
    _unused, proc, root, accepted, opened, processes, monitors = keeper_boundary
    image = oci_image((), {"User": "0:0"})
    (root / marker).mkdir()
    (proc / "uid_map").write_text("0 0 4294967295\n")
    (proc / "root").symlink_to(root, target_is_directory=True)
    pivoted = False
    original_stat = local.os.stat

    def stat_root(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path == "root" and kwargs.get("dir_fd") is not None:
            # The proc root exists before pivot too. Only the new overlay
            # filesystem changes its device; its /etc or /bin stays a directory.
            values = list(result)
            values[2] = os.stat("/").st_dev + int(pivoted)
            return os.stat_result(values)
        return result

    monkeypatch.setattr(local.os, "stat", stat_root)
    machine = local.LocalMachine(
        MachineSpec(image),
        bwrap=proc.parent / "bwrap",
        root=root,
        layers=None,
        mounts=(),
        environment={"PATH": os.environ.get("PATH", "")},
        image=replace(image_process_defaults(image), root=root, root_marker=marker),
        overlay_source=root,
    )
    pending = asyncio.create_task(machine._start_keeper())
    try:
        await asyncio.wait_for(opened.wait(), 5)
        assert not pending.done()
        assert not accepted.exists()
        pivoted = True
        await asyncio.wait_for(pending, 5)
        await asyncio.gather(*(p.wait() for p in processes))
        assert accepted.read_text() == "ready"
    finally:
        await machine.close()
        await asyncio.gather(*monitors)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_uid", [0, 1000])
async def test_image_start_and_overlay_probe_use_the_callers_mount_authority(
    keeper_boundary, monkeypatch, oci_image, caller_uid
):
    _unused, proc, root, accepted, _opened, processes, monitors = keeper_boundary
    monkeypatch.setattr(local.os, "geteuid", lambda: caller_uid)
    (proc / ("root-caller" if caller_uid == 0 else "nonroot-caller")).touch()
    (proc / "uid_map").write_text(f"0 {caller_uid} 1\n")
    (proc / "root").symlink_to(root, target_is_directory=True)
    image = oci_image((), {"User": "0:0"})
    bwrap = proc.parent / "bwrap"
    machine = local.LocalMachine(
        MachineSpec(image),
        bwrap=bwrap,
        root=root,
        layers=None,
        mounts=(),
        environment={"PATH": os.environ.get("PATH", "")},
        image=replace(image_process_defaults(image), root=root),
    )
    try:
        await asyncio.wait_for(machine._start_keeper(), 5)
        await asyncio.gather(*(p.wait() for p in processes))
        assert accepted.read_text() == "ready"
        assert local._probe_overlay_support(bwrap)
    finally:
        await machine.close()
        await asyncio.gather(*monitors)
