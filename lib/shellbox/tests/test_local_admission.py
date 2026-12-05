# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local machine admission: node-level caps on concurrent machines, held across processes.

The cap exists because the #105 OOM post-mortem showed a driver node with 16 rollout-worker
processes each creating local machines: starts overcommitted node memory faster than timeouts
and cleanup reclaimed it. Slots are kernel-held file locks so an OOM-killed worker releases
its slots without any cleanup path running.

Acquisition is asynchronous: a waiter sweeps every slot non-blockingly and backs off between
sweeps, so any freed slot goes to some waiter, and cancelling a waiter — the pair-7 failure,
where a 600 s start timeout abandoned a thread that later took a slot and never released it —
cannot leak a slot because a cancelled waiter holds no lock at all.
"""

import asyncio
import sys

import pytest
from shellbox.backends.local.machine import LocalMachineFactory, MachineAdmission, admission_limit, local_admission_pools
from shellbox.machine import HostImage, MachineSpec
from shellbox.task import single_container_task

WAIT_DEADLINE = 5
"""Long enough for any legitimate wait; short enough to fail a leaked or starved slot."""


@pytest.mark.parametrize("saturated", ["image", "package"])
async def test_partitioned_admission_preserves_each_family_share_across_workers(tmp_path, saturated):
    image, package = local_admission_pools(4, 2, tmp_path)
    other_image, other_package = local_admission_pools(4, 2, tmp_path)
    full, peer, independent = (
        (image, other_image, other_package) if saturated == "image" else (package, other_package, other_image)
    )
    holders = [await full.acquire() for _ in range(2)]
    queued = asyncio.create_task(peer.acquire())
    independent_holders = []
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(queued), timeout=0.05)
        # A full image share cannot consume the reserved grader share, or vice versa.
        independent_holders = [await asyncio.wait_for(independent.acquire(), timeout=1) for _ in range(2)]
        full.release(holders.pop())
        granted = await asyncio.wait_for(queued, timeout=1)
        peer.release(granted)
    finally:
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        for handle in holders:
            full.release(handle)
        for handle in independent_holders:
            independent.release(handle)


def test_admission_caps_concurrent_machines_at_the_budget(tmp_path):
    """At a limit of 2, a third acquire waits until an earlier holder releases."""

    async def scenario():
        admission = MachineAdmission(2, tmp_path)
        first = await admission.acquire()
        second = await admission.acquire()
        assert first is not None and second is not None

        waiter = asyncio.create_task(admission.acquire())
        # Let the waiter sweep once and enter its backoff; a waiter that has not
        # started yet would trivially pass by taking the freed slot immediately.
        await asyncio.sleep(2 * admission.MAX_POLL_DELAY)
        assert not waiter.done(), "a third acquire must wait behind the cap"

        admission.release(first)
        handle = await asyncio.wait_for(waiter, timeout=WAIT_DEADLINE)
        admission.release(handle)
        admission.release(second)

    asyncio.run(scenario())


def test_admission_waiter_takes_any_freed_slot(tmp_path):
    """A waiter must take a freed non-zero slot: pair 7 queued every waiter on slot 0 alone."""

    async def scenario():
        admission = MachineAdmission(3, tmp_path)
        handles = [await admission.acquire() for _ in range(3)]

        waiter = asyncio.create_task(admission.acquire())
        # The waiter must be mid-wait before slot 2 frees, or the first sweep
        # would take it and the test would not exercise the waiting path.
        await asyncio.sleep(2 * admission.MAX_POLL_DELAY)

        admission.release(handles[2])  # Slot 0 stays held: only a sweeping waiter can take this.
        handle = await asyncio.wait_for(waiter, timeout=WAIT_DEADLINE)
        admission.release(handle)
        for handle in handles[:2]:
            admission.release(handle)

    asyncio.run(scenario())


def test_admission_cancelled_waiter_leaks_no_slot(tmp_path):
    """Cancelling a waiting acquire must not take and hold the slot it later sees freed."""

    async def scenario():
        admission = MachineAdmission(1, tmp_path)
        holder = await admission.acquire()

        waiter = asyncio.create_task(admission.acquire())
        # The waiter must be mid-wait, not before its first sweep, so cancelling
        # exercises the waiting path rather than a task that never started.
        await asyncio.sleep(2 * admission.MAX_POLL_DELAY)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        admission.release(holder)
        fresh = await asyncio.wait_for(admission.acquire(), timeout=WAIT_DEADLINE)
        admission.release(fresh)

    asyncio.run(scenario())


def test_admission_all_waiters_complete_once_holders_release(tmp_path):
    """N+k concurrent starts against a limit of N all finish once the holders release."""

    async def scenario():
        admission = MachineAdmission(2, tmp_path)
        holders = [await admission.acquire() for _ in range(2)]

        async def start_then_close():
            handle = await admission.acquire()
            try:
                await asyncio.sleep(0.01)
            finally:
                admission.release(handle)

        starts = [asyncio.create_task(start_then_close()) for _ in range(7)]
        # Let every start wait behind the cap before any slot frees.
        await asyncio.sleep(2 * admission.MAX_POLL_DELAY)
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

    asyncio.run(scenario())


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

    async def reacquire():
        handle = await asyncio.wait_for(factory.admission.acquire(), timeout=WAIT_DEADLINE)
        factory.admission.release(handle)

    asyncio.run(reacquire())


async def _start_and_expect_failure(factory, spec):
    with pytest.raises(RuntimeError, match="simulated creation failure"):
        await factory.create_task(spec)
