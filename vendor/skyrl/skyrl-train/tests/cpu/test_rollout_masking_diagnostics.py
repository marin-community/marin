import asyncio
import dataclasses
import json
from types import SimpleNamespace

import pytest
from finestore.rl.run_diagnostics import Fate, FateReason, TimeoutKind
from rigging.task_errors import ENVIRONMENT_START_TIMEOUT_ERROR
from skyrl_gym.verification import VerificationResult
from skyrl_train.dynamic_sampling import GroupSelectionPolicy, GroupSelectionResult
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.rollout_diagnostics import CONSUMED_DISPOSITION
from skyrl_train.rollouts.buffer import (
    BatchPolicy,
    GroupRewards,
    PayloadReference,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutContentPolicy,
    RolloutGroup,
    RolloutVerdict,
)
from skyrl_train.rollouts.context import TrainingContext
from skyrl_train.rollouts.payloads import MemoryPayloads, ObjectStorePayloads
from skyrl_train.run_diagnostics import rejected_fates
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.trajectory_runners.types import TrajectoryBatch
from skyrl_train.utils.tracking import RecordsTarget
from taskcompendium.grading_result import Outcome
from tests.cpu.task_specs import lowered_task, task_input, text_task


@pytest.mark.asyncio
@pytest.mark.parametrize("object_store, record_diagnostics", [(False, True), (True, True), (False, False)])
@pytest.mark.parametrize("batch_policy, assigned_batch", [(BatchPolicy.FULL_BATCH, 2), (BatchPolicy.ROLLING, 1)])
@pytest.mark.parametrize("rejection", ["fully_masked", "below_minimum_group_size"])
async def test_rejected_payload_keeps_trajectory_diagnostics_and_assigned_batch(
    tmp_path, delivered_telemetry, object_store, rejection, batch_policy, assigned_batch, record_diagnostics
):
    config = RolloutBufferConfig(1, 2, 1, batch_policy, None, None)
    buffer = RolloutBuffer(config)
    committed_payloads = []
    committed_verdicts = []

    async def commit(lease_id, prompt, verdict, payload):
        committed_payloads.append(payload.value)
        committed_verdicts.append(verdict)
        await buffer.commit(lease_id, prompt, verdict, payload)

    # Exercise the real writer and context with local callables standing in for actor RPCs.
    actor = SimpleNamespace(
        commit=SimpleNamespace(remote=commit),
        publish=SimpleNamespace(remote=buffer.publish),
        admit=SimpleNamespace(remote=buffer.admit),
    )
    policy = RolloutContentPolicy(
        GroupAdmissionPolicy(
            GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=2, minimum_group_size=2),
            rollout_logprobs_required=False,
        ),
        GroupSelectionPolicy(None),
        record_diagnostics=record_diagnostics,
    )
    payloads = ObjectStorePayloads(str(tmp_path)) if object_store else MemoryPayloads()
    loader = SimpleNamespace(record_disposition=lambda *args: None, observe=lambda judged: {})
    context = TrainingContext(
        loader, config, actor, policy, None, payloads,
        sampling_params={}, rollout_spans=record_diagnostics,
    )
    # No dispatcher or Ray cluster is needed to read already completed remote work.
    context._failure = asyncio.get_running_loop().create_future()
    await context.publish(1)
    first, rejected = [await buffer.acquire_lease() for _ in range(2)]
    fully_masked = rejection == AdmissionRejection.FULLY_MASKED.value
    # Non-ASCII verifier output exercises the exporter's byte limit, not a character limit.
    grade_reason = "Grader did not write a reward file: " + "\u6f22" * 2000
    batch = TrajectoryBatch(
        prompt_token_ids=[[1], [1]],
        response_ids=[[2], [3]],
        loss_masks=[[0], [0 if fully_masked else 1]],
        rewards=[0.0, 0.0],
        exclude_from_baseline=[True, fully_masked],
        is_last_step=[True, True],
        task_ids=["contrastive-task", "contrastive-task"],
        rollout_ids=["r0", "r1"],
        exception_types=["VerifierRuntimeError", ENVIRONMENT_START_TIMEOUT_ERROR if fully_masked else None],
        verification_results=[
            VerificationResult.error(grade_reason),
            (
                VerificationResult.error("Environment startup timed out")
                if fully_masked
                else VerificationResult.verified(0)
            ),
        ],
        task_outcomes=[Outcome.INFRA_ERROR, Outcome.INFRA_ERROR if fully_masked else Outcome.SUBMISSION_FAILURE],
        stop_reasons=["error", "error" if fully_masked else "total_turn_timeout"],
    )
    group = RolloutGroup(
        batch,
        "rejected-uid",
        1,
        {"input": task_input(lowered_task(text_task(source="calibforge-fixture")))},
    )
    await payloads.writer(actor, policy).write_rollout(rejected, group)
    assert committed_payloads == [None]
    assert list(tmp_path.iterdir()) == []
    # Complete the first batch so the trainer also drains the rejected lookahead group.
    await buffer.commit(
        first.lease_id,
        {},
        RolloutVerdict(
            "accepted-uid", (), GroupSelectionResult.KEEP, GroupRewards((0, 1), (0, 1), True), GeneratedWork(2, 2, 2)
        ),
        PayloadReference("accepted-payload"),
    )
    metadata = await context.next_batch_metadata(stall_timeout=1)
    assert [group.uid for group in metadata.groups] == ["accepted-uid"]
    if not record_diagnostics:
        assert committed_verdicts[0].trajectory_summaries == ()
        assert not delivered_telemetry.select("rollout_group_disposition")
        assert not delivered_telemetry.select("rollout_rejected_trajectory")
        return
    events = delivered_telemetry.select("rollout_group_disposition", disposition=rejection)
    assert len(events) == 1
    event = events[0]
    assert event["attributes"]["step"] == "1"
    assert event["attributes"]["source"] == "calibforge-fixture"
    assert event["body"]["batch_id"] == assigned_batch
    assert event["body"]["rollout_policy_step"] == 1
    assert event["body"]["primary_rejection"] == rejection
    assert event["body"]["trajectory_count"] == 2
    assert json.loads(event["body"]["masked_reasons"]) == (
        {"VerifierRuntimeError": 1, ENVIRONMENT_START_TIMEOUT_ERROR: 1} if fully_masked else {"VerifierRuntimeError": 1}
    )
    summaries = sorted(
        delivered_telemetry.select("rollout_rejected_trajectory"), key=lambda row: row["body"]["row_index"]
    )
    assert len(summaries) == 2
    bodies = [row["body"] for row in summaries]
    assert [body["uid"] for body in bodies] == ["rejected-uid"] * 2
    assert [body["task_id"] for body in bodies] == ["contrastive-task"] * 2
    assert [body["source"] for body in bodies] == ["calibforge-fixture"] * 2
    assert bodies[0]["exception_type"] == "VerifierRuntimeError"
    assert bodies[0]["grade_reason_truncated"] is True
    assert 4090 <= len(bodies[0]["grade_reason"].encode()) <= 4096
    assert grade_reason.startswith(bodies[0]["grade_reason"])
    assert bodies[0]["stop_reason"] == "error"
    assert bodies[0]["baseline_eligible"] is False
    assert bodies[0]["has_loss_tokens"] is False
    assert bodies[1]["grade_status"] == (
        Outcome.INFRA_ERROR.value if fully_masked else Outcome.SUBMISSION_FAILURE.value
    )
    assert bodies[1]["has_loss_tokens"] is (not fully_masked)
    assert bodies[1]["baseline_eligible"] is (not fully_masked)
    assert bodies[1]["stop_reason"] == ("error" if fully_masked else "total_turn_timeout")
    assert all(body["batch_id"] == assigned_batch and body["primary_rejection"] == rejection for body in bodies)

    # Fates read only the run identity; no store is written here.
    run = RecordsTarget(None, "run", "attempt", None)
    fates = rejected_fates(metadata.dispositions, run=run)
    # A consumed group's summaries are the trainer's to record.
    consumed = [dataclasses.replace(outcome, disposition=CONSUMED_DISPOSITION) for outcome in metadata.dispositions]
    assert rejected_fates(consumed, run=run) == []
    assert [(row.rollout_id, row.fate, row.lease_policy_step, row.consume_step) for row in fates] == [
        ("r0", Fate.DROPPED, 1, None),
        ("r1", Fate.DROPPED, 1, None),
    ]
    # A masked rollout keeps its own failure; a trainable one carries its group's rejection.
    assert fates[0].fate_reason == FateReason.GRADER_ERROR
    if fully_masked:
        assert (fates[1].fate_reason, fates[1].timeout_kind) == (FateReason.TIMEOUT, TimeoutKind.SANDBOX_START)
    else:
        assert (fates[1].fate_reason, fates[1].timeout_kind) == (FateReason(rejection), TimeoutKind.TOTAL_TURN)


@pytest.mark.asyncio
async def test_rejected_trajectory_event_survives_empty_string_fields(delivered_telemetry):
    """Empty optional fields must not drop the whole trajectory event.

    Rigging's telemetry drops ``None`` attributes but rejects empty strings, and a rejected
    attribute drops the entire ``rollout_rejected_trajectory`` event through ``_emit``.
    """
    config = RolloutBufferConfig(1, 2, 1, BatchPolicy.ROLLING, None, None)
    buffer = RolloutBuffer(config)

    async def commit(lease_id, prompt, verdict, payload):
        await buffer.commit(lease_id, prompt, verdict, payload)

    actor = SimpleNamespace(
        commit=SimpleNamespace(remote=commit),
        publish=SimpleNamespace(remote=buffer.publish),
        admit=SimpleNamespace(remote=buffer.admit),
    )
    policy = RolloutContentPolicy(
        GroupAdmissionPolicy(
            GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=2, minimum_group_size=2),
            rollout_logprobs_required=False,
        ),
        GroupSelectionPolicy(None),
        record_diagnostics=True,
    )
    loader = SimpleNamespace(record_disposition=lambda *args: None, observe=lambda judged: {})
    context = TrainingContext(
        loader, config, actor, policy, None, MemoryPayloads(),
        sampling_params={}, rollout_spans=True,
    )
    context._failure = asyncio.get_running_loop().create_future()
    await context.publish(1)
    first, rejected = [await buffer.acquire_lease() for _ in range(2)]
    batch = TrajectoryBatch(
        prompt_token_ids=[[1], [1]],
        response_ids=[[2], [3]],
        loss_masks=[[0], [0]],
        rewards=[0.0, 0.0],
        exclude_from_baseline=[True, True],
        is_last_step=[True, True],
        task_ids=["", ""],
        exception_types=["", ""],
        verification_results=[VerificationResult.error("grader unavailable"), VerificationResult.error("ditto")],
        task_outcomes=[Outcome.INFRA_ERROR, Outcome.INFRA_ERROR],
        stop_reasons=["", ""],
    )
    group = RolloutGroup(
        batch,
        "rejected-uid",
        1,
        {"input": task_input(lowered_task(text_task(source="calibforge-fixture")))},
    )
    await MemoryPayloads().writer(actor, policy).write_rollout(rejected, group)
    await buffer.commit(
        first.lease_id,
        {},
        RolloutVerdict(
            "accepted-uid", (), GroupSelectionResult.KEEP, GroupRewards((0, 1), (0, 1), True), GeneratedWork(2, 2, 2)
        ),
        PayloadReference("accepted-payload"),
    )
    metadata = await context.next_batch_metadata(stall_timeout=1)
    assert [group.uid for group in metadata.groups] == ["accepted-uid"]
    summaries = delivered_telemetry.select("rollout_rejected_trajectory")
    assert len(summaries) == 2
    for row in summaries:
        # Empty strings arrive as None and record_event omits them, instead of Rigging
        # rejecting the whole record.
        assert "task_id" not in row["body"]
        assert "exception_type" not in row["body"]
        assert "stop_reason" not in row["body"]
