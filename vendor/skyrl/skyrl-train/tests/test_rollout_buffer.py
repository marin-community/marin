import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from skyrl_train.config.rollout_validation import Refill
from skyrl_train.dynamic_sampling import GroupSelectionResult
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionStalledError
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
@pytest.mark.parametrize("age,window", [(1, None), (8, 2)])
@pytest.mark.parametrize("refill", list(Refill))
async def test_family_leases_fill_batches_reject_wrong_family_and_reopen_slots(refill, age, window):
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=2,
            max_in_flight=None,
            refill=refill,
            samples_per_prompt=2,
            max_staleness_steps=age,
            dispatch_batches=window,
            batch_policy=BatchPolicy.FULL_BATCH,
            dynamic_sampling=None,
            max_candidate_groups=None,
            groups_per_family={"agentic": 1, "math": 1},
        )
    )

    async with asyncio.timeout(BUFFER_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
        await buffer.publish(1)
        first, rejected, *later = [await buffer.acquire_lease() for _ in range(4)]
        pending = tasks.create_task(buffer.acquire_lease())
        assert (first.family, rejected.family) == ("agentic", "math")
        assert [lease.batch_id for lease in (first, rejected, *later)] == [1, 1, 2, 2]
        snapshot = await buffer.sample()
        assert snapshot.families == {"agentic": (1, 2, []), "math": (1, 2, [])}
        if refill is Refill.COMPLETION:
            for lease in (first, rejected, *later):
                for index in range(2):
                    await buffer.finish_response(lease.lease_id, index)
        await asyncio.sleep(0)  # Finished responses still hold their assigned family slots.
        assert not pending.done()
        with pytest.raises(ValueError, match="family does not match its rollout lease"):
            await commit(buffer, first, family=rejected.family)
        others = [first, *later]
        for lease in reversed(others):
            await commit(buffer, lease)
        await commit(buffer, rejected, rejected=True)
        replacement = await pending
        assert (replacement.policy_step, replacement.batch_id, replacement.family) == (1, 1, rejected.family)
        if refill is Refill.COMPLETION:
            for index in range(2):
                await buffer.finish_response(replacement.lease_id, index)
        await commit(buffer, replacement)

        for step in (1, 2):
            if step > 1:
                await buffer.publish(step)
            admission = await buffer.admit(1)
            assert admission.selection is not None
            assert set(buffer.payload_refs(step, [rollout.index for rollout in admission.admitted])) == (
                {first.lease_id, replacement.lease_id} if step == 1 else {lease.lease_id for lease in later}
            )


async def commit_group(buffer: RolloutBuffer, lease: RolloutLease) -> None:
    verdict = RolloutVerdict(
        lease.lease_id, (), GroupSelectionResult.KEEP, GroupRewards((0.0, 1.0), (0.0, 1.0), True), GeneratedWork(2, 2, 20)
    )
    await buffer.commit(lease.lease_id, {"uid": lease.lease_id}, verdict, PayloadReference(lease.lease_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [1, 2])
async def test_rolling_expiry_follows_age_at_fixed_dispatch_window(age):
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

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        await buffer.publish(1)
        slow = await buffer.acquire_lease()
        fast = await buffer.acquire_lease()
        for step in (1, 2):
            pending = tasks.create_task(buffer.acquire_lease())
            await commit_group(buffer, fast)
            assert (await buffer.admit(1)).selection is not None
            await asyncio.sleep(0)
            assert not pending.done()
            await buffer.publish(step + 1)
            fast = await pending
            assert fast.policy_step == step + 1

        await commit_group(buffer, slow)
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
            await commit_group(buffer, lease)
        assert (await buffer.admit(1)).selection is not None
        saved = buffer.snapshot()

        small = RolloutBuffer(replace(config, dispatch_batches=1))
        with pytest.raises(ValueError, match="dispatch window"):
            await small.restore(saved, next_step=2)
        # Even a single saved group may be assigned to a later batch.
        with pytest.raises(ValueError, match="dispatch window"):
            await small.restore(replace(saved, ready=saved.ready[-1:]), next_step=2)

        # Two groups cannot share one slot even when there is room in the next batch.
        crowded = RolloutBuffer(replace(config, batch_size=2))
        await crowded.publish(2)
        for _ in range(2):
            await commit_group(crowded, await crowded.acquire_lease())
        with pytest.raises(ValueError, match="dispatch window"):
            await RolloutBuffer(config).restore(crowded.snapshot(), next_step=2)

        # Both assignments fit a two-batch window, but batch 3 was generated at step 1.
        stricter = RolloutBuffer(replace(config, max_staleness_steps=1))
        with pytest.raises(ValueError, match="staleness"):
            await stricter.restore(saved, next_step=2)

        resumed = RolloutBuffer(replace(config, dispatch_batches=2))
        await resumed.restore(saved, next_step=2)
        for step in (2, 3):
            await resumed.publish(step)
            assert (await resumed.admit(1)).selection is not None


@pytest.mark.asyncio
async def test_empty_batch_reports_wait_once_before_admission_stalls():
    buffer = RolloutBuffer(RolloutBufferConfig(1, 1, 0, BatchPolicy.FULL_BATCH, None, None))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        lease = await buffer.acquire_lease()
        start = await buffer.admit(1, observe=True)
        [wait] = start.readings
        assert (wait.stage, wait.step) == ("wait", 1)
        assert not start.admitted and start.selection is None

        with pytest.raises(GroupAdmissionStalledError):
            await buffer.admit(0.01, observe=True)

        await commit(buffer, lease)
        batch = await buffer.admit(1, observe=True)
        assert batch.selection is not None
        assert [reading.stage for reading in batch.readings] == ["take"]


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
        partial = await buffer.admit(1, observe=True)
        [start] = partial.readings
        assert (start.stage, start.step) == ("wait", 1)
        assert start.families == {"a": (2, 1, [(1, 1, 2), (2, 1, 1)]), "b": (2, 2, [(1, 1, 1)])}
        assert partial.selection is None
        assert [group.uid for group in partial.admitted] == [a2.lease_id, b2.lease_id, a1.lease_id]
        assert partial.ready_count == 1

        b4 = await buffer.acquire_lease()
        await commit(buffer, b3)
        admission = await buffer.admit(1, observe=True)
        assert admission.selection is not None
        [taken] = admission.readings
        assert (taken.stage, taken.step) == ("take", 1)
        assert taken.families["b"] == (2, 2, [(1, 1, 2)])
        after = await buffer.sample()
        assert after.epoch == start.epoch and start.ordinal < taken.ordinal < after.ordinal
        assert after.step == 2
        assert after.families == {"a": (2, 1, [(2, 1, 1)]), "b": (2, 2, [])}
        assert buffer.payload_refs(1, range(4)) == [a2.lease_id, b2.lease_id, a1.lease_id, b3.lease_id]

        await commit(buffer, slow_b)
        await buffer.publish(2)
        await commit(buffer, b4)
        await commit(buffer, a4)
        assert (await buffer.admit(1)).selection is not None
        assert buffer.payload_refs(2, range(4)) == [a3.lease_id, slow_b.lease_id, b4.lease_id, a4.lease_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "age, last_step, reason", [(1, None, "at_next_slot"), (1, 3, "at_next_slot"), (1, 2, "beyond_run"), (8, 2, None)]
)
async def test_rolling_expires_slow_group_when_its_family_fills_the_window(age, last_step, reason):
    buffer = RolloutBuffer(
        RolloutBufferConfig(3, 3, age, BatchPolicy.ROLLING, None, None, {"a": 1, "b": 2}, dispatch_batches=2)
    )
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1, last_step=last_step)
        slow_a, b1, b2 = [await buffer.acquire_lease() for _ in range(3)]
        await commit(buffer, b1)
        await commit(buffer, b2)
        a2, b3 = [await buffer.acquire_lease() for _ in range(2)]
        await commit(buffer, a2)
        assert (await buffer.admit(1)).selection is not None
        b4 = await buffer.acquire_lease()
        assert b4.family == "b"

        await buffer.publish(2, last_step=last_step)
        await commit(buffer, b3)
        a3 = await buffer.acquire_lease()
        await commit(buffer, a3)
        # A is full through step 2, even though B still has room in step 2.
        await commit(buffer, slow_a)
        partial = await buffer.admit(1)
        assert partial.selection is None
        if age == 1:
            assert partial.retries == [{"uid": slow_a.lease_id, "family": "a"}]
        else:
            assert not partial.retries
            assert partial.ready_count == 1
        await commit(buffer, b4)
        batch = await buffer.admit(1)
        assert batch.selection is not None
        assert batch.selection.metrics["async/rejected_count/stale"] == int(age == 1)
        stale = {k: v for k, v in batch.selection.metrics.items() if k.startswith("async/stale_count/")}
        assert stale == ({f"async/stale_count/a/{reason}": 1} if reason else {})
        sample = await buffer.sample()
        assert sample.stale == int(age == 1)
        assert sample.families["a"].completed == ([] if age == 1 else [(3, 1, 1)])
        assert buffer.payload_refs(2, range(3)) == [b3.lease_id, a3.lease_id, b4.lease_id]


@pytest.mark.asyncio
async def test_rolling_expiry_uses_the_published_step_even_after_a_batch_is_taken():
    buffer = RolloutBuffer(RolloutBufferConfig(2, None, 1, BatchPolicy.ROLLING, None, None, {"a": 1, "b": 1}))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        for step in (1, 2):
            await buffer.publish(step, last_step=3)
            if step == 1:
                slow_a, slow_b = [await buffer.acquire_lease() for _ in range(2)]
            for _ in range(2):
                await commit(buffer, await buffer.acquire_lease())
            assert (await buffer.admit(1)).selection is not None

        # Both groups need batch 3. Only B arrives after the buffer publishes step 3.
        await commit(buffer, slow_a)
        await buffer.publish(3, last_step=3)
        await commit(buffer, slow_b)
        for _ in range(2):
            await commit(buffer, await buffer.acquire_lease())
        batch = await buffer.admit(1)
        assert batch.retries == [{"uid": slow_a.lease_id, "family": "a"}, {"uid": slow_b.lease_id, "family": "b"}]
        assert batch.selection.metrics["async/rejected_count/stale"] == 2
        assert batch.selection.metrics["async/stale_count/a/at_next_slot"] == 1
        assert batch.selection.metrics["async/stale_count/b/on_arrival"] == 1
        assert not buffer.take_expiry_metrics()


@pytest.mark.asyncio
async def test_rolling_reports_expiry_after_the_last_batch_once():
    buffer = RolloutBuffer(RolloutBufferConfig(1, None, 1, BatchPolicy.ROLLING, None, None, {"math": 1}))
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        for step in (1, 2, 3):
            await buffer.publish(step, last_step=3)
            if step == 1:
                slow = await buffer.acquire_lease()
            await commit(buffer, await buffer.acquire_lease())
            assert (await buffer.admit(1)).selection is not None

        # The group also arrived late, but its first opening is past the end of training.
        await commit(buffer, slow)
        assert buffer.take_expiry_metrics() == {"async/stale_count/math/beyond_run": 1}
        assert not buffer.take_expiry_metrics()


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
        # Two ready groups fit the smaller window in aggregate but both need the same family slot.
        saved = buffer.snapshot()
        one_family = [row for row in saved.ready if row.prompt["family"] == "a"]
        with pytest.raises(ValueError, match="dispatch window"):
            await RolloutBuffer(replace(config, dispatch_batches=1)).restore(
                replace(saved, ready=one_family), next_step=2
            )
        await restored.restore(saved, next_step=2)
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


@pytest.mark.asyncio
async def test_completion_refill_pools_slots_but_trains_only_complete_groups(monkeypatch):
    now = 0.0
    monkeypatch.setattr("skyrl_train.rollouts.buffer.time", SimpleNamespace(monotonic=lambda: now))
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=1,
            max_in_flight=2,
            max_staleness_steps=8,
            dispatch_batches=3,
            batch_policy=BatchPolicy.ROLLING,
            dynamic_sampling=None,
            max_candidate_groups=None,
            refill=Refill.COMPLETION,
            samples_per_prompt=2,
        )
    )

    async with asyncio.timeout(BUFFER_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
        await buffer.publish(1)
        first, second = await buffer.acquire_lease(), await buffer.acquire_lease()
        await buffer.finish_response(first.lease_id, 0)
        with pytest.raises(ValueError, match="Unexpected response"):
            await buffer.finish_response(first.lease_id, 0)
        with pytest.raises(ValueError, match="unfinished"):
            await commit(buffer, first)
        third = tasks.create_task(buffer.acquire_lease())
        await asyncio.sleep(0)  # Let the waiter check capacity with one free response.
        assert not third.done()
        now = 3.0
        await buffer.finish_response(second.lease_id, 1)
        fast = await third
        for index in range(2):
            await buffer.finish_response(fast.lease_id, index)
        await commit(buffer, fast)
        fourth = tasks.create_task(buffer.acquire_lease())
        await asyncio.sleep(0)  # The three outstanding groups still occupy the entire window.
        assert not fourth.done()
        now = 5.0
        admission = await buffer.admit(1)
        assert buffer.payload_refs(1, [item.index for item in admission.admitted]) == [fast.lease_id]
        assert admission.selection is not None
        metrics = admission.selection.metrics
        assert metrics["async/partial_groups"] == 2
        assert metrics["async/partial_groups_peak"] == 3
        assert metrics["async/dispatch_wait_generation_seconds"] == 3
        assert metrics["async/dispatch_wait_window_seconds"] == 2

        now = 9.0
        await buffer.publish(2)
        assert (await fourth).policy_step == 2
        await buffer.finish_response(first.lease_id, 1)
        await commit(buffer, first)
        admission = await buffer.admit(1)
        assert admission.selection is not None
        metrics = admission.selection.metrics
        assert metrics["async/partial_groups"] == 1
        assert metrics["async/partial_groups_peak"] == 2
        assert metrics["async/dispatch_wait_generation_seconds"] == 0
        assert metrics["async/dispatch_wait_window_seconds"] == 4


@pytest.mark.asyncio
async def test_rolling_refills_across_families_but_keeps_admission_quotas():
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=2,
            max_in_flight=2,
            max_staleness_steps=1,
            batch_policy=BatchPolicy.ROLLING,
            dynamic_sampling=None,
            max_candidate_groups=None,
            groups_per_family={"a": 1, "b": 1},
            refill=Refill.COMPLETION,
            samples_per_prompt=2,
        )
    )
    async with asyncio.timeout(BUFFER_TEST_TIMEOUT):
        await buffer.publish(1)
        slow_a, b = await buffer.acquire_lease(), await buffer.acquire_lease()
        await buffer.finish_response(slow_a.lease_id, 0)
        await buffer.finish_response(b.lease_id, 0)
        # Two response slots are free before either prompt group completes.
        fast_a = await buffer.acquire_lease()
        assert fast_a.family == slow_a.family == "a"
        for index in range(2):
            await buffer.finish_response(fast_a.lease_id, index)
        await commit(buffer, fast_a)
        await buffer.finish_response(slow_a.lease_id, 1)
        await commit(buffer, slow_a)
        assert (await buffer.admit(1)).selection is None
        await buffer.finish_response(b.lease_id, 1)
        await commit(buffer, b)
        assert (await buffer.admit(1)).selection is not None
        assert buffer.payload_refs(1, range(2)) == [fast_a.lease_id, b.lease_id]
