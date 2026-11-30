# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Candidate supervisor: run one request's cases in a fresh machine and report bounded results.

Shellbox sends this source as ``python3 -I -c``, so it uses only the standard library and runs on Python 3.8 or
newer. It reads one JSON request from stdin and prepares the case user and working directory. When it cannot isolate
the cases it writes one line to stderr and exits nonzero before READY_LINE, so no candidate code runs. After
READY_LINE it runs argv once per case and writes one JSON report line. No case inherits its stdout.
"""

import base64
import ctypes
import json
import math
import os
import resource
import select
import shutil
import signal
import stat
import sys
import tempfile
import time

READY_LINE = b'{"ready":true}\n'
CASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
CASE_LANG = "C.UTF-8"
MIB = 1024 * 1024
CHUNK_BYTES = 65536
EXEC_FAILED = 127
REFUSED = 2
# With equal soft and hard RLIMIT_CPU the kernel sends SIGKILL; usage at that kill can trail the limit by a tick.
CPU_TIME_SLACK = 0.1
CLEANUP_PAUSE = 0.001
# Process states that the cleanup counts as stopped: stopped, stopped by a tracer, zombie, dead, and an uninterruptible
# wait. A vfork parent waits uninterruptibly for its child, forever once the child is stopped; SIGKILL ends the wait.
# /proc/<pid>/status shows the state of the process's first thread, which is a zombie once it exits while its other
# threads may still run; the SIGKILL that follows ends every thread.
FROZEN_STATES = frozenset("TtZXD")
PR_SET_DUMPABLE = 4
PR_SET_CHILD_SUBREAPER = 36
PR_SET_NO_NEW_PRIVS = 38


class Refusal(Exception):
    """The supervisor cannot isolate cases here; no candidate code has run."""


class Output:
    """The first ``limit`` bytes of a stream; later bytes are read and discarded."""

    def __init__(self, limit):
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def add(self, chunk):
        room = self.limit - len(self.data)
        self.data += chunk[: max(room, 0)]
        self.truncated = self.truncated or len(chunk) > room


def prctl(option, value):
    if ctypes.CDLL(None, use_errno=True).prctl(option, value, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"prctl({option}) failed: {os.strerror(error)}")


def capabilities_held():
    with open("/proc/self/status") as status:
        fields = dict(line.split(":", 1) for line in status if ":" in line)
    return int(fields["CapPrm"], 16) | int(fields["CapEff"], 16)


def drop_to(uid):
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)


def check_drop(uid):
    """Refuse unless a child can become ``uid`` and then holds no capabilities."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            drop_to(uid)
            if os.getresuid() == (uid, uid, uid) and os.getresgid() == (uid, uid, uid) and not capabilities_held():
                code = 0
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if status != 0:
        raise Refusal(f"cannot run cases as uid {uid} without capabilities")


def check_path(path):
    if not isinstance(path, str) or "\0" in path or any(part in ("", ".", "..") for part in path.split("/")):
        raise Refusal("file paths must be normalized relative paths")


def write_files(workdir, files, owner):
    """Write regular files below ``workdir``, owned by ``owner`` when it is a dedicated case user."""
    for path, text in files.items():
        check_path(path)
        parts = path.split("/")
        directory = workdir
        for part in parts[:-1]:
            directory = os.path.join(directory, part)
            if not os.path.lexists(directory):
                os.mkdir(directory, 0o755)
                if owner is not None:
                    os.lchown(directory, owner, owner)
            if not stat.S_ISDIR(os.lstat(directory).st_mode):
                raise Refusal("file paths conflict")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        descriptor = os.open(os.path.join(directory, parts[-1]), flags, 0o644)
        with os.fdopen(descriptor, "wb") as stream:
            if owner is not None:
                os.fchown(descriptor, owner, owner)
            stream.write(base64.b64decode(text, validate=True))


def mark_inherited_descriptors_close_on_exec():
    for name in os.listdir("/proc/self/fd"):
        try:
            if int(name) > 2:
                os.set_inheritable(int(name), False)
        except OSError:
            pass  # The descriptor of the listing itself is already closed.


def setup(request):
    """Prepare the case user and working directory; return (uid, dedicated, workdir)."""
    os.umask(0o022)
    mark_inherited_descriptors_close_on_exec()
    prctl(PR_SET_DUMPABLE, 0)
    prctl(PR_SET_CHILD_SUBREAPER, 1)
    case_uid = request["case_uid"]
    if case_uid is None:
        if capabilities_held():
            raise Refusal("the supervisor holds capabilities and no case user was given")
    else:
        check_drop(case_uid)
    workdir = tempfile.mkdtemp(prefix="candidate-", dir=os.getcwd())
    if case_uid is not None:
        os.chown(workdir, case_uid, case_uid)
    write_files(workdir, request["files"], case_uid)
    return os.getuid() if case_uid is None else case_uid, case_uid is not None, workdir


def case_rlimits(limits, dedicated):
    memory = limits["memory_mb"] * MIB
    rlimits = [
        (resource.RLIMIT_CPU, math.ceil(limits["cpu_time"])),
        (resource.RLIMIT_AS, memory),
        (resource.RLIMIT_DATA, memory),
        (resource.RLIMIT_FSIZE, limits["file_size_mb"] * MIB),
        (resource.RLIMIT_CORE, 0),
    ]
    if dedicated:
        rlimits.append((resource.RLIMIT_NPROC, limits["processes"]))
    return rlimits


def exec_case(argv, environment, workdir, rlimits, uid, dedicated, pipes):
    """In the forked child: isolate, limit and execute the program; never returns."""
    try:
        signal.set_wakeup_fd(-1)
        for number in (signal.SIGCHLD, signal.SIGPIPE, signal.SIGXFSZ):
            signal.signal(number, signal.SIG_DFL)
        os.setsid()
        for target, descriptor in enumerate(pipes):
            os.dup2(descriptor, target)
        if dedicated:
            drop_to(uid)
        prctl(PR_SET_NO_NEW_PRIVS, 1)
        os.chdir(workdir)
        program = shutil.which(argv[0], path=environment["PATH"])
        if program is None:
            raise FileNotFoundError(f"{argv[0]}: not found")
        # Limits come last: an address-space limit below the supervisor's own size must not fail the steps above.
        for kind, value in rlimits:
            resource.setrlimit(kind, (value, value))
        os.execve(program, argv, environment)
    except BaseException as error:
        os.write(2, f"candidate supervisor could not start the program: {error}\n".encode(errors="replace"))
    os._exit(EXEC_FAILED)


def proc_file(pid, name):
    """The bytes of ``/proc/<pid>/<name>``, or None if the process ended; a process name may hold any byte.

    Nothing else is caught: a process skipped for another error would outlive its case.
    """
    try:
        with open(f"/proc/{pid}/{name}", "rb") as stream:
            return stream.read()
    except (FileNotFoundError, ProcessLookupError):
        return None


def processes_of(uid):
    """Map each process of ``uid`` to its state letter."""
    found = {}
    for name in os.listdir("/proc"):
        if not name.isdigit() or (status := proc_file(name, "status")) is None:
            continue
        # The name comes first and can hold line breaks, which gVisor does not escape, so it can add lines that look
        # like fields; the real fields follow it, so the last line of each field is the real one.
        fields = dict(line.split(b":", 1) for line in status.split(b"\n") if b":" in line)
        if int(fields[b"Uid"].split()[0]) == uid:
            found[int(name)] = fields[b"State"].split()[0].decode()
    return found


def descendants():
    parents = {}
    for name in os.listdir("/proc"):
        if not name.isdigit() or (stat_line := proc_file(name, "stat")) is None:
            continue
        # The name sits in parentheses and can hold ")"; the fields after the last ")" are the real ones.
        parents[int(name)] = int(stat_line.rsplit(b")", 1)[1].split()[1])
    supervisor = os.getpid()
    found = []
    for pid in parents:
        ancestor = parents.get(pid)
        seen = set()
        while ancestor is not None and ancestor not in seen:
            if ancestor == supervisor:
                found.append(pid)
                break
            seen.add(ancestor)
            ancestor = parents.get(ancestor)
    return found


def send(pid, number):
    try:
        os.kill(pid, number)
    except ProcessLookupError:
        pass


def freeze(uid):
    """Stop every process of ``uid``; return them once two consecutive scans find the same ones, all in FROZEN_STATES.

    A stopped process keeps its slot under RLIMIT_NPROC, so a fork storm at its limit cannot refill while it is being
    stopped, as it can between SIGKILLs that free slots one at a time.
    """
    previous = None
    while True:
        current = processes_of(uid)
        if current == previous and FROZEN_STATES.issuperset(current.values()):
            return current
        for pid in current:
            send(pid, signal.SIGSTOP)
        previous = current


def reap_children():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def stop_case_processes(uid, dedicated, main, finished):
    """Kill and reap everything the case started; return the main process's (status, usage) once nothing remains.

    ``finished`` is the main process's (status, usage) if it was already reaped. The supervisor signals each process
    itself and never blocks on one, so no case process can stop, kill or delay anything it waits for; processes that
    keep each other alive, by resuming each other for example, only keep this loop going until the request's deadline.
    """
    while True:
        for pid in freeze(uid) if dedicated else descendants():
            send(pid, signal.SIGKILL)
        if finished is None:
            reaped, status, usage = os.wait4(main, os.WNOHANG)
            if reaped:
                finished = status, usage
        if finished is not None:
            # Only now: a wildcard wait could take the main process's status.
            reap_children()
            if not (processes_of(uid) if dedicated else descendants()):
                return finished
        time.sleep(CLEANUP_PAUSE)


def run_case(argv, environment, workdir, case_input, limits, uid, dedicated, wakeup):
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    stderr_read, stderr_write = os.pipe()
    rlimits = case_rlimits(limits, dedicated)
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        exec_case(argv, environment, workdir, rlimits, uid, dedicated, (stdin_read, stdout_write, stderr_write))
    for descriptor in (stdin_read, stdout_write, stderr_write):
        os.close(descriptor)
    outputs = {stdout_read: Output(limits["output_bytes"]), stderr_read: Output(limits["output_bytes"])}
    poller = select.poll()
    poller.register(wakeup, select.POLLIN)
    for descriptor in outputs:
        poller.register(descriptor, select.POLLIN)
    pending = memoryview(case_input)
    os.set_blocking(stdin_write, False)
    poller.register(stdin_write, select.POLLOUT)
    deadline = started + limits["wall_time"]
    finished = None
    while finished is None and (remaining := deadline - time.monotonic()) > 0:
        for descriptor, _ in poller.poll(math.ceil(remaining * 1000)):
            if descriptor == wakeup:
                os.read(wakeup, CHUNK_BYTES)
            elif descriptor == stdin_write:
                try:
                    pending = pending[os.write(stdin_write, pending[:CHUNK_BYTES]) :]
                except BrokenPipeError:
                    pending = pending[:0]  # The program closed its input.
                if not pending:
                    poller.unregister(stdin_write)
                    os.close(stdin_write)
                    stdin_write = None
            else:
                chunk = os.read(descriptor, CHUNK_BYTES)
                if chunk:
                    outputs[descriptor].add(chunk)
                else:
                    poller.unregister(descriptor)
        reaped, status, usage = os.wait4(pid, os.WNOHANG)
        if reaped:
            finished = status, usage
    timed_out = finished is None
    status, usage = stop_case_processes(uid, dedicated, pid, finished)
    wall_time = time.monotonic() - started
    if stdin_write is not None:
        os.close(stdin_write)
    for descriptor, output in outputs.items():
        while chunk := os.read(descriptor, CHUNK_BYTES):
            output.add(chunk)
        os.close(descriptor)
    cpu_time = usage.ru_utime + usage.ru_stime
    signal_number = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
    if timed_out:
        termination = "wall_time"
    elif signal_number in (signal.SIGKILL, signal.SIGXCPU) and cpu_time >= rlimits[0][1] - CPU_TIME_SLACK:
        termination = "cpu_time"
    elif signal_number is not None:
        termination = "signaled"
    else:
        termination = "exited"
    stdout, stderr = outputs[stdout_read], outputs[stderr_read]
    return {
        "termination": termination,
        "exit_code": None if signal_number is not None else os.WEXITSTATUS(status),
        "signal": signal_number,
        "stdout": base64.b64encode(stdout.data).decode(),
        "stderr": base64.b64encode(stderr.data).decode(),
        "stdout_truncated": stdout.truncated,
        "stderr_truncated": stderr.truncated,
        "cpu_time": cpu_time,
        "wall_time": wall_time,
        "max_rss_kb": usage.ru_maxrss,
    }


def main():
    try:
        request = json.loads(sys.stdin.buffer.read())
        uid, dedicated, workdir = setup(request)
        argv = request["argv"]
        cases = [base64.b64decode(case, validate=True) for case in request["cases"]]
        limits = request["limits"]
    except Exception as error:
        reason = str(error) if isinstance(error, Refusal) else type(error).__name__
        sys.stderr.write(f"candidate supervisor refused: {reason}\n")
        sys.exit(REFUSED)
    environment = {"PATH": CASE_PATH, "HOME": workdir, "LANG": CASE_LANG}
    wakeup_read, wakeup_write = os.pipe()
    os.set_blocking(wakeup_write, False)
    signal.set_wakeup_fd(wakeup_write)
    signal.signal(signal.SIGCHLD, lambda number, frame: None)
    output = sys.stdout.buffer
    output.write(READY_LINE)
    output.flush()
    output.write(b'{"case_uid":%d,"processes_enforced":%s,"cases":[' % (uid, b"true" if dedicated else b"false"))
    for index, case_input in enumerate(cases):
        report = run_case(argv, environment, workdir, case_input, limits, uid, dedicated, wakeup_read)
        output.write((b"," if index else b"") + json.dumps(report, separators=(",", ":")).encode())
    output.write(b"]}\n")
    output.flush()


if __name__ == "__main__":
    main()
