import asyncio

import pytest

from skyrl_train.dynamic_sampling import GroupSelectionResult
from skyrl_train.group_admission import AdmissionRejection
from skyrl_train.rollouts.buffer import (
    BatchPolicy,
    GroupRewards,
    PayloadReference,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutLease,
    RolloutVerdict,
)
from skyrl_train.telemetry import GeneratedWork

BUFFER_TEST_TIMEOUT = 5


async def commit(
    buffer: RolloutBuffer, lease: RolloutLease, *, rejected: bool = False, family: str | None = None
) -> None:
    verdict = RolloutVerdict(
        lease.lease_id,
        (AdmissionRejection.FULLY_MASKED,) if rejected else (),
        None if rejected else GroupSelectionResult.KEEP,
        None if rejected else GroupRewards((0.0, 1.0), (0.0, 1.0), True),
        GeneratedWork(2, 2, 20),
    )
    payload = PayloadReference(None if rejected else lease.lease_id)
    prompt = {"uid": lease.lease_id, "family": family or lease.family}
    await buffer.commit(lease.lease_id, prompt, verdict, payload)


@pytest.mark.asyncio
async def test_family_leases_fill_batches_reject_wrong_family_and_reopen_slots():
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=2,
            max_in_flight=4,
            max_staleness_steps=1,
            batch_policy=BatchPolicy.FULL_BATCH,
            dynamic_sampling=None,
            max_candidate_groups=None,
            groups_per_family={"agentic": 1, "math": 1},
        )
    )

    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        first, rejected, *later = [await buffer.acquire_lease() for _ in range(4)]
        assert (first.family, rejected.family) == ("agentic", "math")
        with pytest.raises(ValueError, match="family does not match its rollout lease"):
            await commit(buffer, first, family=rejected.family)
        others = [first, *later]
        for lease in reversed(others):
            await commit(buffer, lease)
        await commit(buffer, rejected, rejected=True)
        replacement = await buffer.acquire_lease()
        assert (replacement.batch_id, replacement.family) == (1, rejected.family)
        await commit(buffer, replacement)

        for step in (1, 2):
            if step > 1:
                await buffer.publish(step)
            admission = await buffer.admit(1)
            assert admission.selection is not None
            assert set(buffer.payload_refs(step, [rollout.index for rollout in admission.admitted])) == (
                {first.lease_id, replacement.lease_id} if step == 1 else {lease.lease_id for lease in later}
            )


@pytest.mark.asyncio
async def test_rolling_fills_each_family_in_commit_order():
    buffer = RolloutBuffer(RolloutBufferConfig(4, 4, 1, BatchPolicy.ROLLING, None, None, {"a": 2, "b": 2}))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        a1, slow_b, a2, b2 = [await buffer.acquire_lease() for _ in range(4)]
        for lease in (a2, b2, a1):
            await commit(buffer, lease)
        a3, b3, a4 = [await buffer.acquire_lease() for _ in range(3)]
        await commit(buffer, a3)
        partial = await buffer.admit(1)
        assert partial.selection is None
        assert [group.uid for group in partial.admitted] == [a2.lease_id, b2.lease_id, a1.lease_id]
        assert partial.ready_count == 1

        b4 = await buffer.acquire_lease()
        await commit(buffer, b3)
        assert (await buffer.admit(1)).selection is not None
        assert buffer.payload_refs(1, range(4)) == [a2.lease_id, b2.lease_id, a1.lease_id, b3.lease_id]

        await commit(buffer, slow_b)
        await buffer.publish(2)
        await commit(buffer, b4)
        await commit(buffer, a4)
        assert (await buffer.admit(1)).selection is not None
        assert buffer.payload_refs(2, range(4)) == [a3.lease_id, slow_b.lease_id, b4.lease_id, a4.lease_id]


@pytest.mark.asyncio
async def test_rolling_expires_slow_group_when_its_family_fills_the_window():
    buffer = RolloutBuffer(RolloutBufferConfig(3, 3, 1, BatchPolicy.ROLLING, None, None, {"a": 1, "b": 2}))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        slow_a, b1, b2 = [await buffer.acquire_lease() for _ in range(3)]
        await commit(buffer, b1)
        await commit(buffer, b2)
        a2, b3 = [await buffer.acquire_lease() for _ in range(2)]
        await commit(buffer, a2)
        assert (await buffer.admit(1)).selection is not None
        b4 = await buffer.acquire_lease()
        assert b4.family == "b"

        await buffer.publish(2)
        await commit(buffer, b3)
        a3 = await buffer.acquire_lease()
        await commit(buffer, a3)
        # A is full through step 2, even though B still has room in step 2.
        await commit(buffer, slow_a)
        partial = await buffer.admit(1)
        assert partial.selection is None
        assert partial.retries == [{"uid": slow_a.lease_id, "family": "a"}]
        await commit(buffer, b4)
        batch = await buffer.admit(1)
        assert batch.selection is not None
        assert batch.selection.metrics["async/rejected_count/stale"] == 1
        assert buffer.payload_refs(2, range(3)) == [b3.lease_id, a3.lease_id, b4.lease_id]


@pytest.mark.asyncio
async def test_rolling_refills_rejection_and_restores_assigned_batches():
    config = RolloutBufferConfig(2, None, 2, BatchPolicy.ROLLING, None, None, {"a": 1, "b": 1})
    buffer = RolloutBuffer(config)
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        a1, b1, a2, rejected, a3, b3 = [await buffer.acquire_lease() for _ in range(6)]
        await commit(buffer, rejected, rejected=True)
        replacement = await buffer.acquire_lease()
        assert replacement.family == "b"
        for lease in (a1, b1, a3, b3, replacement, a2):
            await commit(buffer, lease)
        assert (await buffer.admit(1)).selection is not None

        restored = RolloutBuffer(config)
        await restored.restore(buffer.snapshot())
        for step, expected in ((2, (a3, b3)), (3, (replacement, a2))):
            await restored.publish(step)
            assert (await restored.admit(1)).selection is not None
            assert restored.payload_refs(step, [0, 1]) == [lease.lease_id for lease in expected]


@pytest.mark.asyncio
async def test_rolling_zero_staleness_refills_only_the_rejected_family():
    buffer = RolloutBuffer(RolloutBufferConfig(2, None, 0, BatchPolicy.ROLLING, None, None, {"a": 1, "b": 1}))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        a, b = [await buffer.acquire_lease() for _ in range(2)]
        await commit(buffer, b)
        await commit(buffer, a, rejected=True)
        replacement = await buffer.acquire_lease()
        assert replacement.family == "a"
        await commit(buffer, replacement)
        assert (await buffer.admit(1)).selection is not None
        waiting = asyncio.create_task(buffer.acquire_lease())
        done, _ = await asyncio.wait([waiting], timeout=0)
        assert not done
        await buffer.publish(2)
        assert (await waiting).policy_step == 2
