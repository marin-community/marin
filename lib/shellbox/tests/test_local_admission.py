"""Local machine admission: node-level caps on concurrent machines, held across processes.

The cap exists because the #105 OOM post-mortem showed a driver node with 16 rollout-worker
processes each creating local machines: starts overcommitted node memory faster than timeouts
and cleanup reclaimed it. Slots are kernel-held file locks so an OOM-killed worker releases
its slots without any cleanup path running.
"""

import asyncio
import sys
import threading
import time

import pytest
from shellbox.backends.local.machine import LocalMachineFactory, MachineAdmission, admission_limit
from shellbox.machine import HostImage, MachineSpec
from shellbox.task import single_container_task


def test_admission_caps_concurrent_machines_at_the_budget(tmp_path):
    """At a limit of 2, a third acquire queues until an earlier holder releases."""
    admission = MachineAdmission(2, tmp_path)
    first = admission.acquire()
    second = admission.acquire()
    assert first is not None and second is not None

    acquired = threading.Event()
    released = threading.Event()

    def third():
        handle = admission.acquire()
        acquired.set()
        time.sleep(0.05)
        admission.release(handle)
        released.set()

    waiter = threading.Thread(target=third, daemon=True)
    waiter.start()
    deadline = time.time() + 0.5
    while waiter.is_alive() and time.time() < deadline and not acquired.is_set():
        time.sleep(0.01)
    assert not acquired.is_set(), "a third acquire must queue behind the cap"

    admission.release(first)
    assert acquired.wait(timeout=2), "releasing a slot must wake the queued acquire"
    assert released.wait(timeout=2)


def test_admission_release_frees_the_slot(tmp_path):
    admission = MachineAdmission(1, tmp_path)
    handle = admission.acquire()
    admission.release(handle)
    again = admission.acquire()  # Must not block: the slot was freed.
    admission.release(again)


def test_admission_release_is_idempotent_for_disabled(tmp_path):
    admission = MachineAdmission(None, tmp_path)
    assert admission.acquire() is None
    admission.release(None)


def test_admission_slots_are_distinct_files(tmp_path):
    admission = MachineAdmission(3, tmp_path)
    paths = admission.slots()
    assert len(paths) == 3
    assert len(set(paths)) == 3


def test_admission_limit_sizes_from_node_memory_and_reservation():
    """Half the node (trainer headroom) divided by one machine's reservation, floored at one."""
    assert admission_limit(704 * 1024, 8192) == 44
    assert admission_limit(1024, 8192) == 1  # A tiny node still admits one machine.
    assert admission_limit(None, 8192) is None  # No readable node limit disables the cap.
    assert admission_limit(704 * 1024, None) is None  # No declared reservation disables the cap.


def test_admission_limit_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        MachineAdmission(0, tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="Machine creation requires the Linux local backend")
def test_machine_creation_failure_releases_the_admission_slot(tmp_path, monkeypatch):
    """A machine whose creation fails must release its slot so the next start is not starved."""
    factory = LocalMachineFactory(max_concurrent_machines=1, image_cache=tmp_path / "cache")

    async def failing_create(self, spec, peer=None, aliases=None):
        raise RuntimeError("simulated creation failure")

    monkeypatch.setattr(LocalMachineFactory, "_create", failing_create)
    spec = single_container_task(MachineSpec(source=HostImage()))

    asyncio.run(_start_and_expect_failure(factory, spec))

    # The slot must be free now: a new acquire returns without deadlock.
    handle = factory.admission.acquire()
    assert handle is not None
    factory.admission.release(handle)


async def _start_and_expect_failure(factory, spec):
    with pytest.raises(RuntimeError, match="simulated creation failure"):
        await factory.create_task(spec)
