# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import numpy as np
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    GradeFailure,
    GradeStatus,
    GradeVerdict,
    GraderSource,
    TaskInputRow,
    iter_rollout_conversations,
    iter_rollouts,
    read_rollout,
    read_rollout_conversation,
    read_rollout_group,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, iter_evaluation_traces, read_evaluations, run_records_root
from omegaconf import OmegaConf
from rigging.task_errors import RetrySettings
from rolloutengine.models import (
    ConversationRecord,
    ModelRequest,
    ModelTurn,
    Prompt,
    RolloutContractError,
    RolloutStep,
    TaskGradeSource,
    Transition,
)
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import PackageSpec
from skyrl_gym.task_records import StepReward, TaskTransition
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _WholeTrajectoryAccumulator, _collect_evaluation_rollouts, _persist_evaluation
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.rollouts.task_projections import WholeTaskProjection, StepTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.rollouts.trace_memory import TraceMemoryLimitExceeded
from skyrl_train.rollouts.training_record import (
    TrainingRollout,
    TrainingStep,
    TrainingTransition,
    without_archived_evidence,
)
from skyrl_train.json_serialization import to_jsonable
from skyrl_train.trajectory_runners.model_clients import DirectModelClient, REASONING_VIOLATIONS_KEY
from skyrl_train.trajectory_runners.types import (
    BatchMetadata,
    RESPONSE_POLICY_STEPS_KEY,
    TaskRequestBatch,
    TokenProvenance,
    TrajectoryID,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import GraderMachine, ReasoningMarkupPolicy, ScriptGrader
from torchdata.stateful_dataloader import StatefulDataLoader
from verifyit.reasoning_markup import ReasoningViolation
from verifyit.spec import ExactSpec

from tests.cpu.task_specs import SHELL_ENVIRONMENT, lowered_task, task_input, text_task


@pytest.mark.asyncio
async def test_completed_multiturn_evidence_is_persisted_and_released_before_slow_sibling(tmp_path):
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()
    traces_released = asyncio.Event()
    finalizers = []
    released = 0
    count = 24
    loop = asyncio.get_running_loop()

    def trace_collected():
        nonlocal released
        released += 1
        if released == count:
            loop.call_soon_threadsafe(traces_released.set)

    class Archive(RolloutArchive):
        def write_trajectory(self, finished, metadata, sampling):
            if finished.rollout.task_id != "slow":
                finalizers.append(weakref.finalize(finished.rollout.conversations[0], trace_collected))
            return super().write_trajectory(finished, metadata, sampling)

    class Episode:
        def __init__(self, spec, _machine):
            self.slow = spec.task.id == "slow"
            self.turns = 0

        async def prepare(self):
            if self.slow:
                slow_started.set()
                await release_slow.wait()
            return Prompt(({"role": "user", "content": "Question"},), {}, tuple(range(4096)))

        async def advance(self, turn):
            self.turns += 1
            return TaskTransition(
                self.turns == 8,
                observations=({"role": "user", "content": "Continue"},),
                token_ids=turn.prompt_token_ids + turn.response_token_ids + (11,),
            )

        async def grade(self, _messages, *, stop_reason, outputs):
            return GradeResult(Outcome.GRADED, 1.0)

        async def close(self):
            pass

    class LongModel(Model):
        async def generate(self, request):
            output = await super().generate(request)
            output["prompt_ids"] = request["prompt_token_ids"]
            output["response_ids"] = [list(range(256))]
            output["response_logprobs"] = [[-0.5] * 256]
            return output

    cfg = get_default_config().generator
    cfg.max_input_length = 16384
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        LongModel(),
        {},
        RetrySettings(),
        sessions={"cat_count": Episode},
        archive=Archive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=64 * 2**20,
        shutdown_timeout=5,
    )
    fast = task_input(lowered_task(text_task(), "cat_count", max_turns=8))
    slow = task_input(lowered_task(text_task().model_copy(update={"id": "slow"}), "cat_count", max_turns=8))
    pending = asyncio.create_task(worker.generate(TaskRequestBatch(rows=(*([fast] * count), slow))))
    try:
        await asyncio.wait_for(slow_started.wait(), 5)
        await asyncio.wait_for(traces_released.wait(), 20)
        assert not pending.done()
        records = list(iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt"))
        assert len(records) == count
        assert all(
            sum(message.generation is not None for message in record.conversations[0].messages) == 8
            for record in records
        )
        release_slow.set()
        rollouts = await asyncio.wait_for(pending, 10)
        assert all(not rollout.conversations for rollout in rollouts)
        assert all(not step.turn.prompt_token_ids for rollout in rollouts for step in rollout.steps)
        assert all(len(rollout.response_token_ids) == 8 * 256 + 7 for rollout in rollouts)
        assert all(rollout.logprobs is not None for rollout in rollouts)
    finally:
        for finalizer in finalizers:
            finalizer.detach()
        release_slow.set()
        await asyncio.gather(pending, return_exceptions=True)
        await worker.shutdown()


@pytest.mark.asyncio
async def test_worker_trace_budget_fails_closed_and_archives_partial_attempt(tmp_path):
    class LargeModel(Model):
        async def generate(self, request):
            output = await super().generate(request)
            output["assistant_messages"][0]["content"] = "x" * 200_000
            output["responses"] = [output["assistant_messages"][0]["content"]]
            return output

    class Episode:
        def __init__(self, _spec, _machine):
            pass

        async def prepare(self):
            return Prompt(({"role": "user", "content": "Question"},), {}, (1,))

        async def advance(self, turn):
            return TaskTransition(False, token_ids=turn.prompt_token_ids + turn.response_token_ids)

        async def close(self):
            pass

    cfg = get_default_config().generator
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        LargeModel(),
        {},
        RetrySettings(),
        sessions={"cat_count": Episode},
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=300_000,
        shutdown_timeout=5,
    )
    row = task_input(lowered_task(text_task(), "cat_count"))
    try:
        with pytest.raises(ExceptionGroup) as caught:
            await worker.generate(TaskRequestBatch(rows=(row,)))
        assert isinstance(caught.value.exceptions[0], TraceMemoryLimitExceeded)
        [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
        assert record.attempt.failure.exception_type == "TraceMemoryLimitExceeded"
        assert sum(message.generation is not None for message in record.conversations[0].messages) == 1
        assert record.attempt.outcome.reward is None
    finally:
        await worker.shutdown()


@pytest.mark.parametrize("projection_type", [WholeTaskProjection, StepTaskProjection])
def test_archive_compaction_preserves_all_projected_training_fields(projection_type):
    cfg = get_default_config().generator
    messages = ({"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"})
    turn = ModelTurn(
        messages[-1],
        (1, 2),
        (3, 4),
        (-0.1, -0.2),
        "stop",
        text="Answer",
        metadata={RESPONSE_POLICY_STEPS_KEY: [0, 0]},
        reasoning_violation=ReasoningViolation.STRAY_END,
    )
    transition = TrainingTransition(done=True, reward=0.5, token_credit=(0.25, 0.75))
    conversation = ConversationRecord(
        messages, (1, 2), (3, 4), (1, 1), (-0.1, -0.2), (RolloutStep(turn, Transition(done=True), 1, messages),)
    )
    rollout = TrainingRollout(
        "fixture",
        messages,
        (1, 2),
        (3, 4),
        (1, 1),
        (-0.1, -0.2),
        GradeResult(Outcome.GRADED, 0.5),
        "stop",
        steps=(TrainingStep(turn, transition, 1, messages),),
        conversations=(conversation, conversation),
        outputs={"file": b"evidence"},
        rollout_id="rollout",
    )
    row = task_input(lowered_task(text_task().model_copy(update={"id": "fixture"})))
    request = TaskRequestBatch(rows=(row,), trajectory_ids=(TrajectoryID("fixture", 0),))
    projection = projection_type(cfg, SimpleNamespace(eos_token_id=99))
    before = projection.project([rollout], request)
    after = projection.project(
        [without_archived_evidence(rollout, step_wise=projection_type is StepTaskProjection)], request
    )
    assert to_jsonable(after) == to_jsonable(before)


@pytest.mark.asyncio
async def test_completed_training_payloads_remain_budgeted_until_siblings_finish(tmp_path):
    count = 12
    gates = [asyncio.Event() for _ in range(count)]
    gates[0].set()
    loop = asyncio.get_running_loop()
    finalizers = []

    class Archive(RolloutArchive):
        def write_trajectory(self, finished, metadata, sampling):
            index = finished.trajectory_id.repetition_id
            if finished.rollout.steps and index + 1 < count:
                finalizers.append(
                    weakref.finalize(finished.rollout.conversations[0], loop.call_soon_threadsafe, gates[index + 1].set)
                )
            return super().write_trajectory(finished, metadata, sampling)

    class LargeModel(Model):
        def __init__(self):
            self.index = 0

        async def generate(self, request):
            index = self.index
            self.index += 1
            await gates[index].wait()
            output = await super().generate(request)
            output["response_ids"] = [list(range(2000))]
            output["response_logprobs"] = [[-0.5] * 2000]
            return output

    cfg = get_default_config().generator
    cfg.sampling_params.max_generate_length = 4096
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        LargeModel(),
        {},
        RetrySettings(),
        archive=Archive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=400_000,
        shutdown_timeout=5,
    )
    row = task_input(lowered_task(text_task()))
    request = TaskRequestBatch(
        rows=(row,) * count, trajectory_ids=tuple(TrajectoryID("group", index) for index in range(count))
    )
    try:
        with pytest.raises(ExceptionGroup) as caught:
            await asyncio.wait_for(worker.generate(request), 10)
        assert any(isinstance(error, TraceMemoryLimitExceeded) for error in caught.value.exceptions)
        records = list(iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt"))
        completed = sum(
            any(message.generation for chat in record.conversations for message in chat.messages) for record in records
        )
        assert 2 <= completed < count
    finally:
        for finalizer in finalizers:
            finalizer.detach()
        await worker.shutdown()


class Model:
    async def generate(self, _request):
        return {
            "token_provenance": TokenProvenance.ENGINE,
            "prompt_ids": [[1]],
            "response_ids": [[2]],
            "responses": ["sample response"],
            "assistant_messages": [{"role": "assistant", "content": "sample response"}],
            "response_logprobs": [[-0.5]],
            "stop_reasons": ["stop"],
        }


@pytest.mark.parametrize("phase", ["train", "eval"])
@pytest.mark.asyncio
async def test_worker_archives_grader_evidence_for_training_and_evaluation(tmp_path, phase):
    command = ("sh", "-c", "echo report; echo grader-diagnostic >&2; exit 1")
    task = text_task().model_copy(
        update={
            "grader": ScriptGrader(
                placement=GraderMachine(
                    environment=SHELL_ENVIRONMENT.model_copy(update={"package_spec": PackageSpec()})
                ),
                argv=command,
            ),
        }
    )
    input_row = TaskInputRow(uri=str(tmp_path / "input.parquet"), index=3)
    task_row = replace(task_input(lowered_task(task, verifier_backend="shellsim")), input_row=input_row)
    request = TaskRequestBatch(
        rows=(task_row,),
        trajectory_ids=(TrajectoryID("sample", 0),),
        batch_metadata=BatchMetadata(11, phase, "eval/" if phase == "eval" else None),
    )
    task_job = RolloutTask(RolloutLease("lease", 11, 12), {"uid": task.id, "input": task_row}, request)
    cfg = get_default_config().generator
    records_uri = run_records_root(str(tmp_path))
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        Model(),
        {"shellsim": ShellSimMachineFactory()},
        RetrySettings(),
        archive=archive,
        max_retained_trace_bytes=2**30,
        shutdown_timeout=5,
    )

    class InspectingBuffer:
        async def write_rollout(self, _lease, group):
            (rollout_id,) = group.trajectory_batch["rollout_ids"]
            record = read_rollout(records_uri, attempt_id="attempt", rollout_id=rollout_id)
            assert record is not None
            # A masked rollout is already visible even if the buffer discards its payload.
            assert not any(group.trajectory_batch["loss_masks"][0])
            self.record = record

    writer = InspectingBuffer()
    try:
        if phase == "train":
            await worker.run_task(task_job, writer)
            record = writer.record
        else:
            eval_config = get_default_config()
            OmegaConf.update(eval_config, "runtime.attempt_id", "attempt", force_add=True)
            eval_config.trainer.export_path = str(tmp_path)
            eval_config.trainer.dump_eval_results = True
            eval_config.generator.eval_n_samples_per_prompt = 2
            loader = StatefulDataLoader([{"input": task_row}], collate_fn=list)
            async with EvaluationPool(2) as pool:
                rollouts = await _collect_evaluation_rollouts(
                    loader, worker, eval_config, None, None, _WholeTrajectoryAccumulator([], []), pool
                )
            _persist_evaluation(eval_config, None, None, rollouts, val_set_name=None)
            [task_result] = read_evaluations(str(tmp_path), attempt_id="attempt", step=EVAL_ONLY_STEP)
            assert len(task_result.answers) == 2
            record = read_rollout(records_uri, attempt_id="attempt", rollout_id=task_result.answers[0].rollout_id)
            assert record is not None
            group = read_rollout_group(records_uri, attempt_id="attempt", group_id=record.attempt.group_id)
            assert [member.attempt.repetition_index for member in group] == [0, 1]
            assert {member.attempt.rollout_id for member in group} == {
                answer.rollout_id for answer in task_result.answers
            }
            assert {
                row.attempt.rollout_id
                for row in iter_rollouts(records_uri, attempt_id="attempt", evaluation_step=task_result.step)
            } == {answer.rollout_id for answer in task_result.answers}
            assert not list(iter_evaluation_traces(str(tmp_path), attempt_id="attempt"))
    finally:
        await worker.shutdown()

    if phase == "train":
        assert record.attempt.group_id == "lease"
        assert read_rollout_group(records_uri, attempt_id="attempt", group_id=record.attempt.group_id) == [record]
        assert list(iter_rollouts(records_uri, attempt_id="attempt", policy_step=11)) == [record]
        assert (record.attempt.policy_step, record.attempt.evaluation_step) == (11, None)
    else:
        assert (record.attempt.policy_step, record.attempt.evaluation_step) == (None, EVAL_ONLY_STEP)
    assert record.attempt.phase == phase
    [conversation] = record.conversations
    [grade] = record.attempt.grades
    assert grade.source is GraderSource.TASK_GRADING
    assert (grade.status, grade.failure, grade.verdict) == (
        GradeStatus.INFRA_ERROR,
        GradeFailure.GRADER_EXIT,
        GradeVerdict.NOT_REPORTED,
    )
    assert grade.score is None
    assert grade.process.exit_code == 1
    assert grade.process.stdout.text == "report\n"
    assert grade.process.stderr.text == "grader-diagnostic\n"
    assert not grade.process.stderr.truncated
    reply = conversation.messages[-1]
    assert reply.message.content == "sample response"
    assert reply.message.content_json is None
    assert reply.generation.prompt_token_ids == [1]
    assert reply.generation.response_token_ids == [2]
    assert reply.generation.logprobs == [-0.5]
    assert record.attempt.input_row == input_row


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned_prompt", [(1, 2, 3), (7, 8, 9)])
async def test_worker_archives_the_partial_rollout_before_propagating_a_fatal_model_error(tmp_path, pinned_prompt):
    model_error = RuntimeError("missing response")
    model_error.add_note("The second model request produced no response.")

    class Episode:
        def __init__(self, _spec, _machine):
            pass

        async def prepare(self):
            return Prompt(({"role": "user", "content": "Question"},), {}, (1,))

        async def advance(self, _turn):
            return TaskTransition(
                False, observations=({"role": "user", "content": "Follow-up"},), token_ids=pinned_prompt
            )

        async def close(self):
            pass

    class FailingModel(Model):
        async def generate(self, request):
            if request["prompt_token_ids"] == [[1, 2, 3]]:
                raise model_error
            return await super().generate(request)

    cfg = get_default_config().generator
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        FailingModel(),
        {},
        RetrySettings(),
        sessions={"cat_count": Episode},
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=2**30,
        shutdown_timeout=5,
    )
    row = task_input(lowered_task(text_task(), "cat_count"))
    try:
        with pytest.raises(ExceptionGroup) as caught:
            await worker.run(TaskRequestBatch(rows=(row,)))
    finally:
        await worker.shutdown()
    [error] = caught.value.exceptions
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    assert record.attempt.stop_reason == "error"
    assert record.attempt.failure.operation == "model"
    [chat] = record.conversations
    assert [entry.message.content for entry in chat.messages] == ["Question", "sample response", "Follow-up"]
    if pinned_prompt == (1, 2, 3):
        assert error is model_error
        assert chat.unanswered_request.prompt_token_ids == [1, 2, 3]
        assert json.loads(record.attempt.failure.diagnostics_json) == {
            "error": "missing response",
            "notes": ["The second model request produced no response."],
        }
    else:
        assert isinstance(error, RolloutContractError)
        assert chat.unanswered_request is None


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_failure", [False, True], ids=["server-error", "disconnected"])
async def test_archive_retains_rendered_prompt_when_serving_fails(tmp_path, transport_failure):
    class UnavailableEngine:
        model_name = "fixture"

        async def tokenize(self, _request):
            return {"tokens": [11, 12, 13]}

        async def chat_completion(self, _request):
            if transport_failure:
                raise ConnectionError("Connection reset")
            return {"error": {"code": 503}, "error_category": "server_error"}

    cfg = get_default_config().generator
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        DirectModelClient(UnavailableEngine()),
        {},
        RetrySettings(max_retries=0),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=2**30,
        shutdown_timeout=5,
    )
    try:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(text_task())),)))
    finally:
        await worker.shutdown()
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    assert (record.attempt.failure.exception_type, record.attempt.failure.provider_status_code) == (
        ("ConnectionError", None) if transport_failure else ("ModelServerError", 503)
    )
    [chat] = record.conversations
    assert chat.unanswered_request.prompt_token_ids == [11, 12, 13]


@pytest.mark.asyncio
async def test_archive_keeps_a_malformed_model_message_and_its_validation_grade(tmp_path):
    class MalformedModel(Model):
        async def generate(self, request):
            output = await super().generate(request)
            output["assistant_messages"] = [{"content": "sample response\ud800"}]
            return output

    cfg = get_default_config().generator
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        MalformedModel(),
        {},
        RetrySettings(),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=2**30,
        shutdown_timeout=5,
    )
    verifier = verifyit_package(ExactSpec(expected=("sample response",)))
    task = text_task().model_copy(update={"grader": verifier.grader})
    try:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(task)),)))
    finally:
        await worker.shutdown()
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    [chat] = record.conversations
    message = chat.messages[-1]
    assert message.message is None
    assert json.loads(message.invalid_message_json) == {"content": "sample response\ud800"}
    [grade] = record.attempt.grades
    assert (grade.source, grade.status, grade.score) == (
        GraderSource.SUBMISSION_VALIDATION,
        GradeStatus.SUBMISSION_FAILURE,
        0.0,
    )


@pytest.mark.asyncio
async def test_archive_keeps_verifier_score_and_worker_rejection(tmp_path):
    class InvalidReasoningModel(Model):
        async def generate(self, request):
            output = await super().generate(request)
            output[REASONING_VIOLATIONS_KEY] = [ReasoningViolation.STRAY_END]
            return output

    verifier = verifyit_package(ExactSpec(expected=("sample response",)))
    task = text_task().model_copy(update={"grader": verifier.grader, "reasoning_markup": ReasoningMarkupPolicy.REJECT})
    cfg = get_default_config().generator
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        InvalidReasoningModel(),
        {},
        RetrySettings(),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        max_retained_trace_bytes=2**30,
        shutdown_timeout=5,
    )
    try:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(task)),)))
    finally:
        await worker.shutdown()
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    [grade] = record.attempt.grades
    assert (grade.source, grade.score) == (GraderSource.TASK_GRADING, 1.0)
    assert (record.attempt.outcome.status, record.attempt.outcome.reward) == (GradeStatus.SUBMISSION_FAILURE, 0.0)


def test_archive_round_trips_generations_and_captured_file(tmp_path):
    prompt = {"role": "system", "content": "Follow the instructions"}
    reply = {
        "role": "assistant",
        "content": "calling a tool",
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}],
    }
    observation = {"role": "tool", "content": {"result": 42}, "tool_call_id": "call-1"}
    answer = {"role": "assistant", "content": "42"}
    followup = {"role": "user", "content": "Explain the result\ud800"}
    options = {"tools": [{"name": "calculator"}]}
    episode_grade = GradeResult(Outcome.GRADED, 0.25)
    first = RolloutStep(
        ModelTurn(reply, (1,), (2,), (-0.1,), "tool_calls", text="<tool>calculator</tool>"),
        Transition(
            done=False, observations=(observation,), data=StepReward(grade=episode_grade, task_grade=episode_grade)
        ),
        0,
        (prompt, reply),
        options,
    )
    second = RolloutStep(
        ModelTurn(
            answer,
            (1, 2, 3),
            (4, 5, 6),
            (-0.2, -0.3, -0.4),
            "stop",
            text="42",
            metadata={RESPONSE_POLICY_STEPS_KEY: [4, 5, UNSTAMPED_POLICY_STEP]},
        ),
        Transition(done=False, observations=(followup,)),
        4,
        (prompt, reply, observation, answer),
        {**options, "temperature": 0},
    )
    conversation = ConversationRecord(
        (prompt, reply, observation, answer),
        (1,),
        (2, 3, 4, 5, 6),
        (1, 0, 1, 1, 1),
        None,
        (first, second),
        unanswered_request=ModelRequest(
            (prompt, reply, observation, answer, followup), options, prompt_token_ids=(1, 2, 3, 4, 5, 6, 7)
        ),
    )
    task = text_task().model_copy(
        update={
            "grader": ScriptGrader(
                argv=("true",),
                placement=GraderMachine(
                    environment=SHELL_ENVIRONMENT.model_copy(update={"package_spec": PackageSpec()})
                ),
            )
        }
    )
    verdict = GradeResult(Outcome.GRADED, 3.0, passed=True, score_min=1.0, score_max=5.0)
    rollout = TrainingRollout(
        task_id=task.id,
        messages=conversation.messages,
        prompt_token_ids=(1,),
        response_token_ids=conversation.response_token_ids,
        loss_mask=conversation.loss_mask,
        logprobs=None,
        grade=GradeResult(Outcome.GRADED, 0.5),
        task_grade=(TaskGradeSource.TASK_GRADING, verdict),
        grade_from_group=True,
        stop_reason="stop",
        outputs={"/workspace/result.txt": b"42\n"},
        conversations=(conversation,),
        rollout_id="rollout",
        rejected_request=ModelRequest(
            ({"role": "user", "content": "A terminal reset"},), {"temperature": 0.25}, prompt_token_ids=(20, 21)
        ),
    )
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    task_row = task_input(lowered_task(task, verifier_backend="shellsim"))
    completed = CompletedRollout(rollout, task_row, TrajectoryID("group", 0), "group", 0, 123)
    peer = replace(
        completed, rollout=replace(rollout, rollout_id="peer", outputs={}), trajectory_id=TrajectoryID("group", 1)
    )
    try:
        metadata = BatchMetadata(4, "train")
        provisional = replace(
            completed, rollout=replace(rollout, grade=GradeResult(Outcome.GRADED, 0.1), grade_from_group=False)
        )
        artifacts = archive.write_trajectory(provisional, metadata, {})
        archive.write_group((peer,), metadata, {})
        archive.write_attempts(
            (replace(completed, rollout=without_archived_evidence(rollout, step_wise=False), artifacts=artifacts),),
            metadata,
            {},
        )
    finally:
        archive.close()
    records_uri = run_records_root(str(tmp_path))
    stored = read_rollout(records_uri, attempt_id="attempt", rollout_id="rollout")
    assert stored is not None
    assert [
        row.attempt.rollout_id for row in read_rollout_group(records_uri, attempt_id="attempt", group_id="group")
    ] == [
        "rollout",
        "peer",
    ]
    verdict, group_grade = stored.attempt.grades
    assert (verdict.source, verdict.score, verdict.verdict) == (GraderSource.TASK_GRADING, 3.0, GradeVerdict.PASS)
    assert (verdict.score_min, verdict.score_max) == (1.0, 5.0)
    assert (group_grade.source, group_grade.score) == (GraderSource.GROUP_GRADER, 0.5)
    assert stored.attempt.outcome.reward == group_grade.score
    chat, rejected = stored.conversations
    assert (
        read_rollout_conversation(records_uri, attempt_id="attempt", rollout_id="rollout", conversation_index=1)
        == rejected
    )
    assert list(iter_rollout_conversations(records_uri, attempt_id="attempt", rollout_id="rollout")) == [chat, rejected]
    system, call, tool, reply, pending = chat.messages
    [turn_grade] = call.generation.grades
    assert (turn_grade.source, turn_grade.score) == (GraderSource.EPISODE, 0.25)
    assert [entry.message.role for entry in chat.messages[:-1]] == ["system", "assistant", "tool", "assistant"]
    assert json.loads(pending.invalid_message_json) == followup
    assert call.generation.prompt_token_ids == [1]
    assert reply.generation.prompt_token_ids == [1, 2, 3]
    assert reply.generation.response_token_ids == [4, 5, 6]
    assert call.generation.response_policy_steps is None
    assert reply.generation.response_policy_steps == [4, 5, None]
    assert system.message.content == "Follow the instructions"
    assert call.generation.response_text == "<tool>calculator</tool>"
    assert reply.generation.response_text is None
    [tool_call] = call.message.tool_calls
    assert tool_call.id == tool.message.tool_call_id
    assert (tool_call.name, json.loads(tool_call.arguments_json)) == ("calculator", "{}")
    assert json.loads(tool_call.attributes_json) == {"type": "function"}
    assert tool.message.content is None
    assert json.loads(tool.message.content_json) == {"result": 42}
    assert json.loads(call.generation.request_options_json) == options
    assert json.loads(reply.generation.request_options_json) == options | {"temperature": 0}
    assert chat.unanswered_request.prompt_token_ids == [1, 2, 3, 4, 5, 6, 7]
    assert rejected.unanswered_request.context_rejected
    assert rejected.unanswered_request.prompt_token_ids == [20, 21]
    assert json.loads(rejected.unanswered_request.request_options_json) == {"temperature": 0.25}
    [artifact] = stored.attempt.artifacts
    assert artifact.path == "/workspace/result.txt"
    assert ReadView(run_records_root(str(tmp_path))).resolve(artifact.uri) == b"42\n"


@pytest.mark.asyncio
async def test_hundred_turn_worker_keeps_live_trace_charge_within_linear_budget():
    class Episode:
        def __init__(self, _spec, _machine):
            self.turns = 0

        async def prepare(self):
            return Prompt(({"role": "user", "content": "Question"},), {}, tuple(range(1000, 5096)))

        async def advance(self, turn):
            self.turns += 1
            return TaskTransition(
                self.turns == 100,
                observations=({"role": "tool", "content": f"{self.turns}:" + "o" * 3584},),
                token_ids=(*turn.prompt_token_ids, *turn.response_token_ids, *range(300000, 300896)),
            )

        async def grade(self, _messages, *, stop_reason, outputs):
            return GradeResult(Outcome.GRADED, 1.0)

        async def close(self):
            pass

    class LongModel(Model):
        async def generate(self, request):
            output = await super().generate(request)
            output["prompt_ids"] = request["prompt_token_ids"]
            output["response_ids"] = [list(range(200000, 200128))]
            output["response_logprobs"] = [[-0.5] * 128]
            output["routed_experts"] = [np.zeros((128, 1, 1), dtype=np.uint8)]
            return output

    cfg = get_default_config().generator
    cfg.max_input_length = 131072
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        LongModel(),
        {},
        RetrySettings(),
        sessions={"cat_count": Episode},
        max_retained_trace_bytes=16 * 2**20,
        shutdown_timeout=5,
    )
    row = task_input(lowered_task(text_task(), "cat_count", max_turns=100))
    try:
        [rollout] = await worker.generate(TaskRequestBatch(rows=(row,)))
        assert len(rollout.steps) == 100
        assert len(rollout.response_token_ids) == 100 * 128 + 99 * 896
        assert sum(rollout.loss_mask) == 100 * 128
        assert rollout.grade.reward == 1.0
    finally:
        await worker.shutdown()
