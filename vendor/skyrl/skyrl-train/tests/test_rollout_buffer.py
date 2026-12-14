import asyncio
from dataclasses import replace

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


@pytest.mark.asyncio
@pytest.mark.parametrize("age,window", [(1, None), (8, 2)])
async def test_family_leases_fill_batches_reject_wrong_family_and_reopen_slots(age, window):
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=2,
            max_in_flight=None,
            max_staleness_steps=age,
            dispatch_batches=window,
            batch_policy=BatchPolicy.FULL_BATCH,
            dynamic_sampling=None,
            max_candidate_groups=None,
            groups_per_family={"agentic": 1, "math": 1},
        )
    )

    async def commit(lease: RolloutLease, *, rejected: bool = False, family: str | None = None) -> None:
        verdict = RolloutVerdict(
            lease.lease_id,
            (AdmissionRejection.FULLY_MASKED,) if rejected else (),
            None if rejected else GroupSelectionResult.KEEP,
            None if rejected else GroupRewards((0.0, 1.0), (0.0, 1.0), True),
            GeneratedWork(2, 2, 20),
        )
        payload = PayloadReference(None if rejected else lease.lease_id)
        await buffer.commit(lease.lease_id, {"family": family if family is not None else lease.family}, verdict, payload)

    async with asyncio.timeout(5):
        await buffer.publish(1)
        first, rejected, *later = [await buffer.acquire_lease() for _ in range(4)]
        pending = asyncio.create_task(buffer.acquire_lease())
        await asyncio.sleep(0)
        assert not pending.done()
        assert (first.family, rejected.family) == ("agentic", "math")
        with pytest.raises(ValueError, match="family does not match its rollout lease"):
            await commit(first, family=rejected.family)
        others = [first, *later]
        for lease in reversed(others):
            await commit(lease)
        await commit(rejected, rejected=True)
        replacement = await pending
        assert (replacement.policy_step, replacement.batch_id, replacement.family) == (1, 1, rejected.family)
        await commit(replacement)

        for step in (1, 2):
            if step > 1:
                await buffer.publish(step)
            admission = await buffer.admit(1)
            assert admission.selection is not None
            assert set(buffer.payload_refs(step, [rollout.index for rollout in admission.admitted])) == (
                {first.lease_id, replacement.lease_id} if step == 1 else {lease.lease_id for lease in later}
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [1, 2])
async def test_rolling_dispatch_window_does_not_expire_slow_group(age):
    """A two-batch window can train a group two steps late only if the age limit allows it."""
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=1,
            max_in_flight=None,
            max_staleness_steps=age,
            dispatch_batches=2,
            batch_policy=BatchPolicy.ROLLING,
            dynamic_sampling=None,
            max_candidate_groups=None,
        )
    )

    async def commit(lease: RolloutLease) -> None:
        verdict = RolloutVerdict(
            lease.lease_id, (), GroupSelectionResult.KEEP, GroupRewards((0.0, 1.0), (0.0, 1.0), True), GeneratedWork(2, 2, 20)
        )
        await buffer.commit(lease.lease_id, {"uid": lease.lease_id}, verdict, PayloadReference(lease.lease_id))

    async with asyncio.timeout(5):
        await buffer.publish(1)
        slow = await buffer.acquire_lease()
        fast = await buffer.acquire_lease()
        for step in (1, 2):
            pending = asyncio.create_task(buffer.acquire_lease())
            await commit(fast)
            assert (await buffer.admit(1)).selection is not None
            await asyncio.sleep(0)
            assert not pending.done()
            await buffer.publish(step + 1)
            fast = await pending
            assert fast.policy_step == step + 1

        await commit(slow)
        result = await buffer.admit(1)
        if age == 1:
            assert result.selection is None
            assert result.retries == [{"uid": slow.lease_id}]
        else:
            assert result.selection is not None
            assert not result.retries
            assert [(r.uid, r.policy_step) for r in result.admitted] == [(slow.lease_id, 1)]


@pytest.mark.asyncio
async def test_resume_requires_space_for_saved_groups_and_their_full_batch_ids():
    config = RolloutBufferConfig(
        batch_size=1,
        max_in_flight=None,
        max_staleness_steps=2,
        batch_policy=BatchPolicy.FULL_BATCH,
        dynamic_sampling=None,
        max_candidate_groups=None,
    )
    buffer = RolloutBuffer(config)
    async with asyncio.timeout(5):
        await buffer.publish(1)
        for _ in range(3):
            lease = await buffer.acquire_lease()
            verdict = RolloutVerdict(
                lease.lease_id, (), GroupSelectionResult.KEEP, GroupRewards((0.0, 1.0), (0.0, 1.0), True), GeneratedWork(2, 2, 20)
            )
            await buffer.commit(lease.lease_id, {"uid": lease.lease_id}, verdict, PayloadReference(lease.lease_id))
        assert (await buffer.admit(1)).selection is not None
        saved = buffer.snapshot()

        small = RolloutBuffer(replace(config, dispatch_batches=1))
        with pytest.raises(ValueError, match="dispatch window"):
            await small.restore(saved)
        # Even a single saved group may be assigned to a later batch.
        await small.restore(replace(saved, ready=saved.ready[-1:]))
        with pytest.raises(ValueError, match="dispatch window"):
            await small.publish(2)

        resumed = RolloutBuffer(replace(config, dispatch_batches=2))
        await resumed.restore(saved)
        for step in (2, 3):
            await resumed.publish(step)
            assert (await resumed.admit(1)).selection is not None
