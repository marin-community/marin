# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run trusted grading functions in children forked from a warm server process.

The server is a single-threaded Python process that imports the modules a grader needs once,
then forks one child per call. Each call runs on its child's main thread, where signal-based
timeouts work, and the caller kills the process group of a child that misses its deadline. Forking from the server
rather than the caller keeps the caller's threads and ``__main__`` out of the child.
"""

import importlib
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from types import FunctionType
from typing import TypeVar

T = TypeVar("T")
SOCKET_NAME = "server.sock"


class DeadlineExceeded(TimeoutError):
    """The forked call missed its deadline, and its child was killed."""


class ForkFailure(RuntimeError):
    """The fork server or its child ended without returning a result."""


@dataclass(frozen=True)
class _Server:
    process: subprocess.Popen
    address: str


_servers: dict[tuple[str, ...], _Server] = {}
_servers_lock = threading.Lock()


def call_forked(function: Callable[..., T], *args: object, timeout: float, preload: Sequence[str]) -> T:
    """Call one trusted top-level function in a child forked from a server that imported ``preload``.

    Raises ``DeadlineExceeded`` when the call misses ``timeout`` and ``ForkFailure`` when no result
    comes back. An exception the function raises is re-raised here.
    """
    if not isinstance(function, FunctionType) or function.__qualname__ != function.__name__:
        raise TypeError("forked grading requires an importable top-level function")
    deadline = time.monotonic() + timeout
    try:
        with _connect(tuple(preload)) as connection:
            if not connection.poll(max(0.0, deadline - time.monotonic())):
                raise DeadlineExceeded("the fork server did not start a child before the deadline")
            pid = connection.recv()
            connection.send((function, args))
            if not connection.poll(max(0.0, deadline - time.monotonic())):
                os.killpg(pid, signal.SIGKILL)
                raise DeadlineExceeded("forked grading exceeded its deadline")
            succeeded, value = connection.recv()
    except DeadlineExceeded:
        raise
    except (OSError, EOFError) as error:
        raise ForkFailure("forked grading ended without a result") from error
    if succeeded:
        return value
    raise value


def _connect(preload: tuple[str, ...]) -> Connection:
    with _servers_lock:
        server = _servers.get(preload)
        if server is None or server.process.poll() is not None:
            server = _servers[preload] = _start(preload)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(server.address)
    except OSError:
        client.close()
        raise
    return Connection(client.detach())


def _start(preload: tuple[str, ...]) -> _Server:
    # The server exits when its stdin closes, which happens when this process exits.
    process = subprocess.Popen(
        [sys.executable, "-m", __name__, *preload],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    address = process.stdout.readline().decode().strip()
    if not address:
        process.kill()
        process.wait()
        raise ForkFailure("the fork server exited before it was ready")
    return _Server(process, address)


def _serve(preload: Sequence[str]) -> None:
    for name in preload:
        importlib.import_module(name)
    # Children are never waited on; ignoring SIGCHLD lets the kernel reap them.
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        address = os.path.join(directory, SOCKET_NAME)
        listener.bind(address)
        listener.listen(socket.SOMAXCONN)
        sys.stdout.write(address + "\n")
        sys.stdout.flush()
        # Nothing reads stdout after the address, so grader output goes to stderr.
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        while True:
            ready, _, _ = select.select([listener, sys.stdin], [], [])
            if sys.stdin in ready:
                return
            client, _ = listener.accept()
            if os.fork() == 0:
                listener.close()
                _run_child(client)
            client.close()


def _run_child(client: socket.socket) -> None:
    code = 1
    try:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        os.setpgid(0, 0)
        with Connection(client.detach()) as connection:
            connection.send(os.getpid())
            function, args = connection.recv()
            try:
                result = (True, function(*args))
            except Exception as error:
                result = (False, error)
            connection.send(result)
        code = 0
    finally:
        os._exit(code)


if __name__ == "__main__":
    _serve(sys.argv[1:])
