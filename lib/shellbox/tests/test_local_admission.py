# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local machine admission: node-level caps on concurrent machines, held across processes.

Rollout workers on one node are separate processes creating local machines, so starts
overcommit node memory faster than timeouts and cleanup reclaim it unless they queue.
Slots are kernel-held file locks, so a worker that dies releases its slots without running
cleanup.

A cancelled waiter holds no lock.
"""

import asyncio
import sys

import pytest
from shellbox.backends.local.machine import (
    LocalMachineFactory,
    MachineAdmission,
    admission_limit,
    close_group_members,
    try_lock,
)
from shellbox.machine import HostImage, MachineSpec
from shellbox.task import single_container_task

WAIT_DEADLINE = 5
"""Long enough for any legitimate wait; short enough to fail a leaked or starved slot."""


def zero_sweep_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make admission sweep without a real delay, so a test never waits on the clock."""
    monkeypatch.setattr(MachineAdmission, "POLL_DELAY", 0.0)
    monkeypatch.setattr(MachineAdmission, "MAX_POLL_DELAY", 0.0)


async def let_waiters_sweep() -> None:
    """Yield to every runnable waiter so each has swept the slots at least once."""
    await asyncio.sleep(0)
    await asyncio.sleep(0)


def test_admission_caps_concurrent_machines_at_the_budget(tmp_path, monkeypatch):
    """At a limit of 2, a third acquire waits until an earlier holder releases."""
    zero_sweep_backoff(monkeypatch)

    async def scenario():
        admission = MachineAdmission(2, tmp_path)
        first = await admission.acquire()
        second = await admission.acquire()
        assert first is not None and second is not None

        waiter = asyncio.create_task(admission.acquire())
        # A waiter that has not swept the slots yet would trivially pass by taking
        # the freed slot immediately.
        await let_waiters_sweep()
        assert not waiter.done(), "a third acquire must wait behind the cap"

        admission.release(first)
        handle = await asyncio.wait_for(waiter, timeout=WAIT_DEADLINE)
        admission.release(handle)
        admission.release(second)

    asyncio.run(scenario())


def test_admission_waiter_takes_any_freed_slot(tmp_path, monkeypatch):
    """A waiter takes a freed non-zero slot; a blocking wait on slot 0 would starve it."""
    zero_sweep_backoff(monkeypatch)

    async def scenario():
        admission = MachineAdmission(3, tmp_path)
        handles = [await admission.acquire() for _ in range(3)]

        waiter = asyncio.create_task(admission.acquire())
        # The waiter must be mid-wait before slot 2 frees, or the first sweep
        # would take it and the test would not exercise the waiting path.
        await let_waiters_sweep()

        admission.release(handles[2])  # Slot 0 stays held: only a sweeping waiter can take this.
        handle = await asyncio.wait_for(waiter, timeout=WAIT_DEADLINE)
        admission.release(handle)
        for handle in handles[:2]:
            admission.release(handle)

    asyncio.run(scenario())


def test_admission_cancelled_waiter_leaks_no_slot(tmp_path, monkeypatch):
    """Cancelling a waiting acquire must not take and hold the slot it later sees freed."""
    zero_sweep_backoff(monkeypatch)

    async def scenario():
        admission = MachineAdmission(1, tmp_path)
        holder = await admission.acquire()

        waiter = asyncio.create_task(admission.acquire())
        # The waiter must be mid-wait, not before its first sweep, so cancelling
        # exercises the waiting path rather than a task that never started.
        await let_waiters_sweep()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        admission.release(holder)
        fresh = await asyncio.wait_for(admission.acquire(), timeout=WAIT_DEADLINE)
        admission.release(fresh)

    asyncio.run(scenario())


def test_admission_all_waiters_complete_once_holders_release(tmp_path, monkeypatch):
    """N+k concurrent starts against a limit of N all finish once the holders release."""
    zero_sweep_backoff(monkeypatch)

    async def scenario():
        admission = MachineAdmission(2, tmp_path)
        holders = [await admission.acquire() for _ in range(2)]

        async def start_then_close():
            handle = await admission.acquire()
            try:
                await asyncio.sleep(0)
            finally:
                admission.release(handle)

        starts = [asyncio.create_task(start_then_close()) for _ in range(7)]
        await let_waiters_sweep()
        for handle in holders:
            admission.release(handle)
        await asyncio.wait_for(asyncio.gather(*starts), timeout=WAIT_DEADLINE)

    asyncio.run(scenario())


def test_admission_release_frees_the_slot(tmp_path):
    async def scenario():
        admission = MachineAdmission(1, tmp_path)
        handle = await admission.acquire()
        admission.release(handle)
        again = await asyncio.wait_for(admission.acquire(), timeout=WAIT_DEADLINE)
        admission.release(again)

    asyncio.run(scenario())


def test_admission_release_is_idempotent_for_disabled(tmp_path):
    async def scenario():
        admission = MachineAdmission(None, tmp_path)
        assert await admission.acquire() is None
        admission.release(None)
        admission.release(None)

    asyncio.run(scenario())


def test_admission_limit_sizes_from_node_memory_and_reservation():
    """The allowed share of node memory divided by one machine's reservation, floored at one."""
    assert admission_limit(704 * 1024, 8192, 0.5) == 44
    assert admission_limit(1024, 8192, 0.5) == 1  # A tiny node still admits one machine.
    assert admission_limit(None, 8192, 0.5) is None  # No readable node limit disables the cap.
    assert admission_limit(704 * 1024, None, 0.5) is None  # No declared reservation disables the cap.


@pytest.mark.skipif(sys.platform != "linux", reason="Machine creation requires the Linux local backend")
def test_machine_creation_failure_releases_the_admission_slot(tmp_path, monkeypatch):
    """A machine whose creation fails must release its slot so the next start is not starved."""
    factory = LocalMachineFactory(max_concurrent_machines=1, image_cache=tmp_path / "cache")

    async def failing_create(self, spec, bwrap, peer=None, aliases=None):
        # The failing start holds the group's only slot while it runs, so its
        # failure is what has to free it.
        slot = factory.admission.slots()[0]
        with open(slot, "a+b") as handle:
            assert not try_lock(handle.fileno()), "the failing start must hold the group's slot"
        raise RuntimeError("simulated creation failure")

    monkeypatch.setattr(LocalMachineFactory, "_create", failing_create)
    spec = single_container_task(MachineSpec(source=HostImage()))

    asyncio.run(_start_and_expect_failure(factory, spec))

    # The slot must be free now: a new acquire returns without deadlock.

    async def reacquire():
        handle = await asyncio.wait_for(factory.admission.acquire(), timeout=WAIT_DEADLINE)
        factory.admission.release(handle)

    asyncio.run(reacquire())


async def _start_and_expect_failure(factory, spec):
    with pytest.raises(RuntimeError, match="simulated creation failure"):
        await factory.create_task(spec)


def test_group_slot_is_held_until_every_member_teardown_returns():
    """A raising teardown must not free the slot while a peer's teardown still runs."""
    order: list[str] = []

    class SlowMember:
        async def _close_local(self) -> None:
            await asyncio.sleep(0.01)
            order.append("slow done")

    class RaisingMember:
        async def _close_local(self) -> None:
            order.append("raising")
            raise RuntimeError("teardown failed")

    class RecordingAdmission:
        def release(self, handle) -> None:
            order.append("slot released")

    async def scenario():
        with pytest.raises(RuntimeError, match="teardown failed"):
            await close_group_members([RaisingMember(), SlowMember()], (), RecordingAdmission(), object())

    asyncio.run(scenario())
    assert order == ["raising", "slow done", "slot released"], order
