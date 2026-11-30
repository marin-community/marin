# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Allocate TCP ports before a server can bind them."""

import errno
import logging
import os
import socket
import sys
import tempfile
import threading
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from itertools import chain
from pathlib import Path
from random import randrange

from filelock import FileLock, Timeout

DYNAMIC_TCP_PORTS = range(20_000, 24_000)
logger = logging.getLogger(__name__)


def _probe_tcp_port(port: int) -> None:
    # Detect conflicts on every interface without opening a listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", port))
    if socket.has_ipv6:
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                probe.bind(("::", port))
        except OSError as error:
            if error.errno not in (errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL):
                raise


def _try_lock_port(port: int) -> Callable[[], None] | None:
    if sys.platform == "linux":
        # Host-network containers share abstract socket names across filesystems.
        lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            lock.bind(f"\0rigging-tcp-port-{port}")
        except BaseException as error:
            lock.close()
            if isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
                return None
            raise
        return lock.close

    directory = Path(tempfile.gettempdir()) / f"rigging-tcp-ports-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    file_lock = FileLock(directory / str(port), thread_local=False)
    try:
        file_lock.acquire(timeout=0)
    except Timeout:
        return None
    return file_lock.release


class PortAllocator:
    """Hold TCP port allocations until released or the allocator is discarded."""

    def __init__(self, port_range: range = DYNAMIC_TCP_PORTS):
        self._ports = port_range
        self._locks: dict[int, Callable[[], None] | None] = {}
        self._mutex = threading.Lock()

    def allocate(self, count: int = 1, *, excluded: Collection[int] = ()) -> list[int]:
        """Allocate a batch of free ports, or release the partial batch on failure."""
        if count == 0:
            return []
        with self._mutex, ExitStack() as rollback:
            selected: dict[int, Callable[[], None]] = {}
            first = randrange(len(self._ports)) if self._ports else 0
            for port in chain(self._ports[first:], self._ports[:first]):
                if port in excluded or port in self._locks:
                    continue
                release = _try_lock_port(port)
                if release is None:
                    continue
                try:
                    _probe_tcp_port(port)
                except BaseException as error:
                    release()
                    if isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
                        continue
                    raise
                rollback.callback(release)
                selected[port] = release
                if len(selected) == count:
                    self._locks.update(selected)
                    rollback.pop_all()
                    return list(selected)
        raise RuntimeError(f"No free TCP ports for {count} allocations in {self._ports.start}-{self._ports.stop - 1}")

    def reserve(self, ports: Iterable[int]) -> None:
        """Restore allocations for servers that may already have bound their ports."""
        with self._mutex, ExitStack() as rollback:
            selected: dict[int, Callable[[], None] | None] = {}
            for port in ports:
                if port in self._locks or port in selected:
                    continue
                release = _try_lock_port(port)
                if release is None:
                    # Another process claimed the lease while this worker was down.
                    # Keep tracking the live task and exclude the port locally.
                    logger.warning("TCP port %d already has a lease during reservation", port)
                else:
                    rollback.callback(release)
                selected[port] = release
            self._locks.update(selected)
            rollback.pop_all()

    def release(self, ports: Iterable[int]) -> None:
        """Release allocations owned by this allocator."""
        with self._mutex:
            for port in ports:
                if (release := self._locks.pop(port, None)) is not None:
                    release()


# Keep process-lifetime leases open until the launcher exits.
_process_ports = PortAllocator()


def allocate_tcp_port(port: int = 0, *, excluded: Collection[int] = ()) -> int:
    """Use a supplied port or allocate one for the lifetime of this process."""
    return port or _process_ports.allocate(excluded=excluded)[0]


@contextmanager
def lease_tcp_port(port: int = 0, *, excluded: Collection[int] = ()) -> Iterator[int]:
    """Use a supplied port or allocate one until context exit."""
    if port:
        yield port
        return
    ports = _process_ports.allocate(excluded=excluded)
    try:
        yield ports[0]
    finally:
        _process_ports.release(ports)
