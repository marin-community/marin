import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import ray
import torch
from rigging.task_errors import ENVIRONMENT_START_TIMEOUT_ERROR, ErrorIdentity
from skyrl_gym.verification import VerificationResult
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
    RolloutVerdict,
)
from skyrl_train.rollouts.context import RolloutRequestSpec, TrainingContext, TrainingContextState
from skyrl_train.rollouts.loader import PromptLoader, SeededPasses
from skyrl_train.rollouts.payloads import MemoryPayloads, ObjectStorePayloads
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.trajectory_runners.types import TrajectoryBatch
from skyrlrecipe.declared import MaskedRowBudget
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
    context = TrainingContext(loader, config, actor, policy, None, None, payloads, rollout_spans=record_diagnostics)
    # No dispatcher or Ray cluster is needed to read already completed remote work.
    context._failure = asyncio.get_running_loop().create_future()
    await context.publish(1)
    first, rejected = [await buffer.acquire_lease() for _ in range(2)]
    fully_masked = rejection == AdmissionRejection.FULLY_MASKED.value
    # Non-ASCII verifier output exercises the exporter's byte limit, not a character limit.
    grade_reason = "Grader did not write a reward file: " + "\u6f22" * 2000
    errors = [
        ErrorIdentity(exception_type="UnexpectedTaskFailure"),
        ErrorIdentity(exception_type=ENVIRONMENT_START_TIMEOUT_ERROR) if fully_masked else None,
    ]
    batch = TrajectoryBatch(
        prompt_token_ids=[[1], [1]],
        response_ids=[[2], [3]],
        loss_masks=[[0], [0 if fully_masked else 1]],
        rewards=[0.0, 0.0],
        exclude_from_baseline=[True, fully_masked],
        is_last_step=[True, True],
        task_ids=["contrastive-task", "contrastive-task"],
        error_identities=errors,
        exception_types=[error.exception_type if error is not None else None for error in errors],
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
    assert (
        sum(delivered_telemetry.values("task_rollout_errors", role="trainer", error_type="UnexpectedTaskFailure")) == 1
    )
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
        {"UnexpectedTaskFailure": 1, ENVIRONMENT_START_TIMEOUT_ERROR: 1}
        if fully_masked
        else {"UnexpectedTaskFailure": 1}
    )
    summaries = sorted(
        delivered_telemetry.select("rollout_rejected_trajectory"), key=lambda row: row["body"]["row_index"]
    )
    assert len(summaries) == 2
    bodies = [row["body"] for row in summaries]
    assert [body["uid"] for body in bodies] == ["rejected-uid"] * 2
    assert [body["task_id"] for body in bodies] == ["contrastive-task"] * 2
    assert [body["source"] for body in bodies] == ["calibforge-fixture"] * 2
    assert bodies[0]["exception_type"] == "UnexpectedTaskFailure"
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


class _PromptRows(list[dict]):
    def uid(self, index: int) -> str:
        return self[index]["uid"]

    label = uid

    def collate_fn(self, items: list[dict]) -> list[dict]:
        return items


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_checkpoint", [False, True], ids=["current", "legacy"])
async def test_masked_row_budget_resumes_with_pending_generated_work(
    tmp_path, monkeypatch, delivered_telemetry, legacy_checkpoint
):
    config = RolloutBufferConfig(1, 3, 2, BatchPolicy.ROLLING, None, None)
    policy = RolloutContentPolicy(
        GroupAdmissionPolicy(
            GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=4, minimum_group_size=2),
            rollout_logprobs_required=False,
        ),
        GroupSelectionPolicy(None),
    )
    prompts = _PromptRows({"uid": uid} for uid in ("first", "reported", "pending", "rejected"))
    payloads = ObjectStorePayloads(str(tmp_path / "rollouts"))
    # Local callables stand in for the Ray transport.
    monkeypatch.setattr(ray, "kill", lambda actor: None)

    @asynccontextmanager
    async def open_context(state: TrainingContextState | None = None):
        buffer = RolloutBuffer(config)

        async def snapshot():
            return buffer.snapshot()

        actor = SimpleNamespace(
            admit=SimpleNamespace(remote=buffer.admit),
            commit=SimpleNamespace(remote=buffer.commit),
            publish=SimpleNamespace(remote=buffer.publish),
            snapshot=SimpleNamespace(remote=snapshot),
            restore=SimpleNamespace(remote=buffer.restore),
        )
        loader = PromptLoader(
            prompts,
            SeededPasses(len(prompts), seed=0, shuffle=False),
            batch_size=config.batch_size,
            minimum_pool_size=config.max_untrained_groups + 1,
            max_stale_retries=0,
            max_unusable_groups=2,
        )
        context = TrainingContext(
            loader,
            config,
            actor,
            policy,
            RolloutRequestSpec(4, {}),
            None,
            payloads,
            rollout_spans=False,
            masked_row_budget=MaskedRowBudget(max_fraction=0.5, window_steps=3),
        )
        if state is not None:
            await context.load_state_dict(state)
        await context.pause_and_drain()
        context.start()
        try:
            yield context, buffer, payloads.writer(actor, policy)
        finally:
            await context.close()

    async with asyncio.timeout(10), open_context() as (context, buffer, writer):
        await context.publish(1)

        async def write_group(prompt: dict, loss_masks: list[list[int]]) -> None:
            lease = await buffer.acquire_lease()
            batch = TrajectoryBatch(
                prompt_token_ids=[[1]] * 4,
                response_ids=[[2]] * 4,
                loss_masks=loss_masks,
                rewards=[0.0] * 4,
                exclude_from_baseline=[not any(mask) for mask in loss_masks],
            )
            await writer.write_rollout(lease, RolloutGroup(batch, prompt["uid"], lease.policy_step, prompt))

        first, reported, pending, rejected = prompts
        partial_masks = [[0], [0], [1], [1]]
        await write_group(first, partial_masks)
        await write_group(reported, partial_masks)
        metadata = await context.next_batch_metadata(stall_timeout=1)
        assert [group.uid for group in metadata.groups] == ["first"]

        # The next batch is already counted. Only these later commits await reporting.
        await write_group(rejected, [[0]] * 4)
        await write_group(pending, partial_masks)
        state = await context.state_dict()

    if legacy_checkpoint:
        # Dataclass instances from older pickles omit these fields from their instance state.
        del vars(state)["masked_row_counts"]
        del vars(state)["pending_generated_work"]
    checkpoint = tmp_path / "data.pt"
    torch.save(state, checkpoint)
    saved_state = torch.load(checkpoint, map_location="cpu", weights_only=False)

    async with asyncio.timeout(10), open_context(saved_state) as (context, _, _):
        await context.publish(2)
        metadata = await context.next_batch_metadata(stall_timeout=1)
        assert [group.uid for group in metadata.groups] == ["reported"]
        await context.publish(3)
        if legacy_checkpoint:
            metadata = await context.next_batch_metadata(stall_timeout=1)
            assert [group.uid for group in metadata.groups] == ["pending"]
        else:
            with pytest.raises(RuntimeError, match=r"step 3: 10/16 rows"):
                await context.next_batch_metadata(stall_timeout=1)

    samples = delivered_telemetry.values("work_completed", role="trainer", work_kind="sample", weights_step="1")
    assert sum(samples) == (8 if legacy_checkpoint else 16)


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
    context = TrainingContext(loader, config, actor, policy, None, None, MemoryPayloads(), rollout_spans=True)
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
