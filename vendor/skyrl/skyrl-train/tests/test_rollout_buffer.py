import asyncio

import pytest

from skyrl_train.dynamic_sampling import GroupSelectionPolicy, GroupSelectionResult
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.rollouts.buffer import (
    BatchPolicy,
    GroupRewards,
    PayloadReference,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutContentPolicy,
    RolloutGroup,
    RolloutLease,
    RolloutVerdict,
)
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.trajectory_runners.types import TrajectoryBatch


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
        assert (first.family, rejected.family) == ("agentic", "math")
        with pytest.raises(ValueError, match="family does not match its rollout lease"):
            await commit(first, family=rejected.family)
        others = [first, *later]
        for lease in reversed(others):
            await commit(lease)
        await commit(rejected, rejected=True)
        replacement = await buffer.acquire_lease()
        assert (replacement.batch_id, replacement.family) == (1, rejected.family)
        await commit(replacement)

        for step in (1, 2):
            if step > 1:
                await buffer.publish(step)
            admission = await buffer.admit(1)
            assert admission.selection is not None
            assert set(buffer.payload_refs(step, [rollout.index for rollout in admission.admitted])) == (
                {first.lease_id, replacement.lease_id} if step == 1 else {lease.lease_id for lease in later}
            )


def _group(
    uid: str,
    lengths: list[int],
    excluded: list[bool],
    exception_types: list[str | None] | None = None,
    masked: list[bool] | None = None,
) -> RolloutGroup:
    """One group whose masked rows, by default the excluded ones, carry no loss tokens."""
    masked = excluded if masked is None else masked
    batch = TrajectoryBatch(
        prompt_token_ids=[[1]] * len(lengths),
        response_ids=[[2] * length for length in lengths],
        loss_masks=[[int(not row_masked)] * length for length, row_masked in zip(lengths, masked, strict=True)],
        rewards=[float(index % 2) for index in range(len(lengths))],
        exclude_from_baseline=excluded,
        exception_types=exception_types,
    )
    return RolloutGroup(batch, uid, 1, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("record_diagnostics", [True, False])
async def test_trained_batch_compares_rows_excluded_from_baseline(record_diagnostics):
    buffer = RolloutBuffer(RolloutBufferConfig(2, 2, 0, BatchPolicy.FULL_BATCH, None, None))
    policy = RolloutContentPolicy(
        GroupAdmissionPolicy(
            GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=4, minimum_group_size=2),
            rollout_logprobs_required=False,
        ),
        GroupSelectionPolicy(None),
        record_diagnostics=record_diagnostics,
    )

    async def train(step: int, *groups: RolloutGroup) -> dict[str, float]:
        await buffer.publish(step)
        for group in groups:
            lease = await buffer.acquire_lease()
            await buffer.commit(lease.lease_id, group.prompt, policy.verdict(group), PayloadReference(group.uid))
        admission = await buffer.admit(1)
        assert [rollout.uid for rollout in admission.admitted] == [group.uid for group in groups]
        metrics = admission.selection.metrics
        return {key: value for key, value in metrics.items() if key.startswith("async/baseline_")}

    async with asyncio.timeout(5):
        masked = await train(
            1,
            _group(
                "timeouts",
                [2, 4, 6, 10],
                [False, False, True, True],
                [None, None, "VerifierTimeoutError", "TrialTimeoutError"],
            ),
            # The 3-token row has no loss tokens but stays in the baseline, as an overlong-filtered response does.
            _group("untyped", [2, 3, 4, 8], [False, False, False, True], masked=[False, True, False, True]),
        )
        clean = await train(2, _group("short", [1] * 4, [False] * 4), _group("long", [3] * 4, [False] * 4))

    if not record_diagnostics:
        # Rows without recorded summaries are unmeasured, not free of exclusions.
        assert masked == clean == {}
        return
    # Excluded rows have 6, 10 and 8 tokens; included rows 2 + 4 + 2 + 3 + 4 = 15 tokens over 5 rows.
    assert masked == {
        "async/baseline_excluded_count": 3,
        "async/baseline_excluded_count/TrialTimeoutError": 1,
        "async/baseline_excluded_count/VerifierTimeoutError": 1,
        "async/baseline_excluded_count/_unknown": 1,
        "async/baseline_excluded_response_tokens_mean": 8.0,
        "async/baseline_included_response_tokens_mean": 3.0,
    }
    assert clean == {
        "async/baseline_excluded_count": 0,
        "async/baseline_included_response_tokens_mean": 2.0,
    }
