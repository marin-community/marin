# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import socket
from multiprocessing.connection import Connection

import pytest
from rigging.port_lease import PortAllocator, allocate_tcp_port, lease_tcp_port


def _hold_process_port(pipe: Connection) -> None:
    pipe.send(allocate_tcp_port())
    pipe.recv()


@pytest.mark.parametrize("family, host", [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")])
def test_allocator_skips_occupied_tcp_port(family, host):
    if family == socket.AF_INET6 and not socket.has_ipv6:
        pytest.skip("IPv6 support is required")
    with socket.socket(family, socket.SOCK_STREAM) as occupied:
        occupied.bind((host, 0))
        port = occupied.getsockname()[1]
        allocator = PortAllocator(range(port, port + 1))
        with pytest.raises(RuntimeError):
            allocator.allocate()

    assert allocator.allocate() == [port]
    allocator.release([port])


def test_other_allocators_skip_port_until_owner_exits():
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe()
    child = context.Process(target=_hold_process_port, args=(sender,))
    child.start()
    sender.close()
    try:
        assert receiver.poll(10)
        port = receiver.recv()
        allocator = PortAllocator(range(port, port + 1))
        with pytest.raises(RuntimeError):
            allocator.allocate()

        child.kill()
        child.join(5)
        assert allocator.allocate() == [port]
        allocator.release([port])
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
        receiver.close()


def test_exhausted_batch_releases_its_partial_allocation():
    with lease_tcp_port() as port:
        pass
    allocator = PortAllocator(range(port, port + 1))
    with pytest.raises(RuntimeError):
        allocator.allocate(2)
    assert allocator.allocate() == [port]
    allocator.release([port])


def test_reserve_restores_an_allocation_for_a_bound_port():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        restored = PortAllocator(range(port, port + 1))
        restored.reserve([port])

    other = PortAllocator(range(port, port + 1))
    with pytest.raises(RuntimeError):
        other.allocate()
    restored.release([port])
    assert other.allocate() == [port]
    other.release([port])


def test_reserve_keeps_contested_port_unavailable_to_this_allocator():
    previous = PortAllocator()
    (port,) = previous.allocate()
    allocator = PortAllocator(range(port, port + 1))

    allocator.reserve([port])
    previous.release([port])

    with pytest.raises(RuntimeError):
        allocator.allocate()
    allocator.release([port])
    assert allocator.allocate() == [port]
    allocator.release([port])
