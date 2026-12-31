# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a local machine whose network is only for setup: online setup, then fail-closed offline commands.

Run it inside the execution environment that will host the sandbox (for a container profile, an in-region
Iris job). It creates one machine with ``NetworkPolicy.ALLOW`` and ``offline_after_setup``, proves the setup
command reaches the worker's network, calls ``finish_setup``, and proves later commands cannot reach the
setup listener, DNS, or a public endpoint while the machine's own loopback and local transfers still work.
Exits nonzero when the cutoff is missing or loopback is broken.
"""

import asyncio
import os
import socket
from pathlib import Path

from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.machine import (
    Command,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    finish_setup,
)

PUBLIC_TARGET = ("pypi.org", 443)
"""A public address the cluster's egress policy may allow; reported online to show what setup could reach."""
PROBE_TIMEOUT = 5
"""Seconds one probe connection attempt may take."""
UNREACHABLE = ("EAFNOSUPPORT", "ECONNREFUSED", "ECONNRESET", "EHOSTUNREACH", "ENETDOWN", "ENETUNREACH", "ETIMEDOUT")
"""Errnos and resolution failures that mean the target is unreachable; any other failure fails the probe."""
NETNS_FIELD = "netns: "
"""The guest probe's namespace line, which carries the network namespace inode."""
GUEST_CHECK = "/app/check_network_cutoff.py"
"""Where the probe uploads this file after the cutoff, proving local transfers still work."""

PROBE = f"""\
import errno
import os
import socket
import sys

UNREACHABLE = {list(UNREACHABLE)}

def state(error):
    name = errno.errorcode.get(error.errno) or type(error).__name__
    return name if name in UNREACHABLE or name in ("TimeoutError", "gaierror") else "ERROR " + name

def describe(address, port):
    try:
        socket.create_connection((address, port), timeout={PROBE_TIMEOUT}).close()
    except OSError as error:
        return state(error)
    return "REACHED"

def resolve(name):
    try:
        socket.getaddrinfo(name, {PUBLIC_TARGET[1]})
    except OSError as error:
        return state(error)
    return "RESOLVED"

worker = int(sys.argv[2])
print("netns:", os.stat("/proc/self/ns/net").st_ino)
print("interfaces:", " ".join(line.split(":")[0].strip() for line in open("/proc/net/dev").readlines()[2:]))
print("routes:", open("/proc/net/route").read().strip().splitlines()[1:])
worker_state = describe("127.0.0.1", worker)
dns = resolve({PUBLIC_TARGET[0]!r})
public = describe({PUBLIC_TARGET[0]!r}, {PUBLIC_TARGET[1]})
print("worker loopback:", worker_state)
print("dns:", dns)
print("public:", public)
if worker_state.startswith("ERROR") or dns.startswith("ERROR") or public.startswith("ERROR"):
    print("probe error")
    sys.exit(3)
if sys.argv[1] == "online":
    sys.exit(0 if worker_state == "REACHED" else 1)
listener = socket.create_server(("127.0.0.1", 0))
socket.create_connection(listener.getsockname(), timeout={PROBE_TIMEOUT}).close()
listener.close()
print("own loopback: ok")
sys.exit(0 if worker_state != "REACHED" and dns != "RESOLVED" and public != "REACHED" else 1)
"""


def host_netns() -> str:
    return str(os.stat("/proc/self/ns/net").st_ino)


def guest_netns(output: str) -> str:
    line = next(line for line in output.splitlines() if line.startswith(NETNS_FIELD))
    return line.removeprefix(NETNS_FIELD)


async def probe(machine, mode: str, worker_port: int) -> str:
    result = await machine.run(Command(("python3", "-c", PROBE, mode, str(worker_port)), timeout=120))
    output = result.stdout.decode(errors="replace")
    print(f"--- guest {mode} (exit {result.exit_code}) ---\n{output.rstrip()}")
    if result.stderr:
        print(result.stderr.decode(errors="replace").rstrip())
    assert result.exit_code == 0, f"The guest's {mode} probe failed"
    return output


async def main() -> None:
    source = Path(__file__)
    factory = LocalMachineFactory()
    spec = MachineSpec(
        PackageSpec(pypi_packages=()),
        workdir="/app",
        network=NetworkPolicy.ALLOW,
        capabilities=MachineCapability.NETWORK | MachineCapability.NETWORK_CUTOFF,
        offline_after_setup=True,
    )
    assert factory.matches(spec), "The local factory must match a setup-only network"
    host = host_netns()
    print("host netns:", host)
    with socket.create_server(("127.0.0.1", 0)) as worker:
        worker_port = worker.getsockname()[1]
        machine = await factory.create(spec)
        try:
            online = await probe(machine, "online", worker_port)
            assert guest_netns(online) == host, "Setup must share the worker's network namespace"
            await finish_setup(machine, machine.spec)
            offline = await probe(machine, "offline", worker_port)
            assert guest_netns(offline) != host, "Commands must leave the worker's namespace"
            # A second cutoff keeps the first and leaves a usable machine.
            await machine.block_network()
            await probe(machine, "offline", worker_port)
            await machine.upload(source, GUEST_CHECK)
            copied = await machine.run(Command(("wc", "-c", GUEST_CHECK)))
            assert copied.exit_code == 0, copied
            assert int(copied.stdout.split()[0]) == source.stat().st_size, copied
        finally:
            await machine.close()
    assert host_netns() == host, "The cutoff changed the worker's own network namespace"
    print("PASS: online setup, then fail-closed offline commands with working loopback and local transfers")


if __name__ == "__main__":
    asyncio.run(main())
