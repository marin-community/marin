# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    GradeFailure,
    GradeStatus,
    GradeVerdict,
    GraderSource,
    TaskInputRow,
    chat_template_arguments,
    iter_rollout_conversations,
    iter_rollouts,
    read_rollout,
    read_rollout_conversation,
    read_rollout_group,
    wire_messages,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, iter_evaluation_traces, read_evaluations, run_records_root
from omegaconf import OmegaConf
from rigging.task_errors import RetrySettings
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from rolloutengine.models import (
    ATTEMPT_SECONDS_METRIC,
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
from shellbox.context import ShellboxContext
from shellbox.machine import PackageSpec
from skyrl_gym.task_records import StepReward, TaskTransition
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _WholeTrajectoryAccumulator, _collect_evaluation_rollouts, _persist_evaluation
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.trajectory_runners.model_clients import DirectModelClient, REASONING_VIOLATIONS_KEY
from skyrl_train.trajectory_runners.trajectory_processing import prepare_trajectory_request
from skyrl_train.trajectory_runners.types import (
    BatchMetadata,
    RESPONSE_POLICY_STEPS_KEY,
    TaskRequestBatch,
    TokenProvenance,
    TrajectoryID,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import GraderMachine, ReasoningMarkupPolicy, ScriptGrader
from tokenizers import Tokenizer, models, pre_tokenizers
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizerFast
from verifyit.reasoning_markup import ReasoningViolation
from verifyit.spec import ExactSpec

from tests.cpu.task_specs import SHELL_ENVIRONMENT, lowered_task, task_input, text_task

_ALPHABET = tuple(pre_tokenizers.ByteLevel.alphabet())


def no_op_grader_task():
    """A task whose grader exits without running, for archive tests that need no verifier evidence."""
    return text_task().model_copy(
        update={
            "grader": ScriptGrader(
                argv=("true",),
                placement=GraderMachine(
                    environment=SHELL_ENVIRONMENT.model_copy(update={"package_spec": PackageSpec()})
                ),
            )
        }
    )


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


@pytest.mark.parametrize(
    ("phase", "dataset", "reply_cap"),
    [
        ("train", "PrincetonPLI/Goedel-Prover-V3-train", 32_768),
        ("train", "smartie-calibforge-rebuilt", 16_384),
        ("eval", "PrincetonPLI/Goedel-Prover-V3-train", 4_096),
    ],
    ids=["goedel-train", "other-train", "goedel-eval"],
)
@pytest.mark.asyncio
async def test_worker_archives_grader_evidence_for_training_and_evaluation(tmp_path, phase, dataset, reply_cap):
    command = ("sh", "-c", "echo report; echo grader-diagnostic >&2; exit 1")
    task = text_task(source=dataset).model_copy(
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
    task_row = replace(task_input(lowered_task(task, verifier=True)), input_row=input_row)
    prompt = {"uid": task.id, "input": task_row}
    config = get_default_config()
    config.environment.task_sessions.task_spec.by_dataset = {
        "PrincetonPLI/Goedel-Prover-V3-train": {"max_tokens": 32_768},
    }
    cfg = config.generator
    cfg.n_samples_per_prompt = 1
    cfg.max_input_length = 49_152
    cfg.sampling_params.max_generate_length = 16_384
    cfg.eval_sampling_params.max_generate_length = 4_096
    request, _ = prepare_trajectory_request(
        [prompt], 1, get_sampling_params_for_backend(cfg.backend, cfg.sampling_params), "train", 11
    )
    task_job = RolloutTask(RolloutLease("lease", 11, 12), prompt, request)
    records_uri = run_records_root(str(tmp_path))
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        Model(),
        ShellboxContext((ShellSimMachineFactory(),)),
        RetrySettings(),
        archive=archive,
        shutdown_timeout=5,
        dataset_overrides=config.environment.task_sessions.task_spec.by_dataset,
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
            OmegaConf.update(config, "runtime.attempt_id", "attempt", force_add=True)
            config.trainer.export_path = str(tmp_path)
            config.trainer.dump_eval_results = True
            cfg.eval_n_samples_per_prompt = 2
            loader = StatefulDataLoader([{"input": task_row}], collate_fn=list)
            async with EvaluationPool(2) as pool:
                rollouts = await _collect_evaluation_rollouts(
                    loader, worker, config, None, None, _WholeTrajectoryAccumulator([], []), pool
                )
            _persist_evaluation(config, None, None, rollouts, val_set_name=None)
            [task_result] = read_evaluations(str(tmp_path), attempt_id="attempt", step=EVAL_ONLY_STEP)
            assert len(task_result.answers) == 2
            record = read_rollout(records_uri, attempt_id="attempt", rollout_id=task_result.answers[0].rollout_id)
            assert record is not None
            group = read_rollout_group(records_uri, attempt_id="attempt", group_id=record.attempt.group_id)
            assert [member.attempt.repetition_index for member in group] == [0, 1]
            assert {member.attempt.rollout_id for member in group} == {answer.rollout_id for answer in task_result.answers}
            assert {
                row.attempt.rollout_id
                for row in iter_rollouts(records_uri, attempt_id="attempt", evaluation_step=task_result.step)
            } == {
                answer.rollout_id for answer in task_result.answers
            }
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
    assert json.loads(record.attempt.sampling_json)["max_tokens"] == reply_cap
    assert {metric.name: metric.value for metric in record.attempt.metrics}[ATTEMPT_SECONDS_METRIC] > 0
    [conversation] = record.conversations
    [grade] = record.attempt.grades
    assert grade.source is GraderSource.TASK_GRADING
    assert (grade.status, grade.failure, grade.verdict) == (
        GradeStatus.INFRA_ERROR, GradeFailure.GRADER_EXIT, GradeVerdict.NOT_REPORTED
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
        ShellboxContext(),
        RetrySettings(),
        sessions={"cat_count": Episode},
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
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
    assert [entry.message.content for entry in chat.messages] == [
        "Question", "sample response", "Follow-up"
    ]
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
        ShellboxContext(),
        RetrySettings(max_retries=0),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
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
        ShellboxContext(),
        RetrySettings(),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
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
        GraderSource.SUBMISSION_VALIDATION, GradeStatus.SUBMISSION_FAILURE, 0.0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["wrong answer", "sample response", None], ids=["failed", "passed", "attempt"])
async def test_worker_preserves_passing_timeout_grades_and_masks_failures(tmp_path, response):
    class TimedOutModel(Model):
        async def generate(self, _request):
            if response is None:
                await asyncio.Future()
            output = await super().generate(_request)
            output["responses"] = [response]
            output["assistant_messages"] = [{"role": "assistant", "content": response}]
            output["stop_reasons"] = ["total_turn_timeout"]
            return output

    cfg = get_default_config().generator
    OmegaConf.update(
        cfg, "error_handling", {"mask_exceptions": ["AgentTimeoutError"], "enable_error_classification": True}
    )
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        TimedOutModel(),
        ShellboxContext(),
        RetrySettings(),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
        shutdown_timeout=5,
        dataset_overrides={"fixture": {"attempt_timeout": 0.1}} if response is None else {},
    )
    verifier = verifyit_package(ExactSpec(expected=("sample response",)))
    task = text_task().model_copy(update={"grader": verifier.grader})
    try:
        batch = await asyncio.wait_for(worker.run(TaskRequestBatch(rows=(task_input(lowered_task(task)),))), timeout=5)
    finally:
        await worker.shutdown()
    passed = response == "sample response"
    assert batch["exclude_from_baseline"] == [not passed]
    assert batch["loss_masks"] == [[int(passed)]]
    if passed:
        assert batch["rewards"] == [1.0]
    else:
        assert batch["error_treatments"] == ["mask"]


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
        ShellboxContext(),
        RetrySettings(),
        archive=RolloutArchive(str(tmp_path), "attempt", "run"),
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


@pytest.mark.parametrize(
    ("reported_pass", "expected_verdict"),
    [(True, GradeVerdict.PASS), (None, GradeVerdict.FAIL)],
    ids=["explicit-verdict", "derived-verdict"],
)
def test_archive_round_trips_generations_and_captured_file(tmp_path, reported_pass, expected_verdict):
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
            done=False,
            observations=(observation,),
            data=StepReward(
                grade=episode_grade,
                task_grade=episode_grade,
                reward=0.25,
                reward_components={"shape": 0.1},
            ),
        ),
        0,
        1,
        options,
    )
    second = RolloutStep(
        ModelTurn(
            answer, (1, 2, 3), (4, 5, 6), (-0.2, -0.3, -0.4), "stop", text="42",
            metadata={RESPONSE_POLICY_STEPS_KEY: [4, 5, UNSTAMPED_POLICY_STEP]},
        ),
        Transition(done=False, observations=(followup,)),
        4,
        3,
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
    task = no_op_grader_task()
    verdict = GradeResult(Outcome.GRADED, 3.0, passed=reported_pass, score_min=1.0, score_max=5.0)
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
    archive = RolloutArchive(str(tmp_path), "attempt", "run", {"enable_thinking": True})
    task_row = task_input(lowered_task(task, verifier=True))
    completed = CompletedRollout(rollout, task_row, TrajectoryID("group", 0), "group", 0, 123)
    deadline_grade = GradeResult(Outcome.INFRA_ERROR, None, failure=GradingFailure.VERIFIER_DEADLINE)
    peer = replace(
        completed,
        rollout=replace(
            rollout,
            rollout_id="peer",
            outputs={},
            grade=deadline_grade,
            task_grade=(TaskGradeSource.TASK_GRADING, deadline_grade),
            grade_from_group=False,
        ),
        trajectory_id=TrajectoryID("group", 1),
    )
    try:
        archive.write_group((peer, completed), BatchMetadata(4, "train"), {})
    finally:
        archive.close()
    records_uri = run_records_root(str(tmp_path))
    stored = read_rollout(records_uri, attempt_id="attempt", rollout_id="rollout")
    assert stored is not None
    group = read_rollout_group(records_uri, attempt_id="attempt", group_id="group")
    assert [row.attempt.rollout_id for row in group] == ["rollout", "peer"]
    [failed_grade] = group[1].attempt.grades
    assert (failed_grade.status, failed_grade.score, failed_grade.failure) == (
        GradeStatus.INFRA_ERROR, None, "verifier_deadline"
    )
    verdict, group_grade = stored.attempt.grades
    assert (verdict.source, verdict.score, verdict.verdict) == (GraderSource.TASK_GRADING, 3.0, expected_verdict)
    assert (verdict.score_min, verdict.score_max) == (1.0, 5.0)
    assert (group_grade.source, group_grade.score, group_grade.verdict) == (
        GraderSource.GROUP_GRADER,
        0.5,
        GradeVerdict.NOT_REPORTED,
    )
    assert json.loads(stored.attempt.chat_template_kwargs_json) == {"enable_thinking": True}
    assert stored.attempt.outcome.reward == group_grade.score
    chat, rejected = stored.conversations
    assert read_rollout_conversation(records_uri, attempt_id="attempt", rollout_id="rollout", conversation_index=1) == rejected
    assert list(iter_rollout_conversations(records_uri, attempt_id="attempt", rollout_id="rollout")) == [chat, rejected]
    system, call, tool, reply, pending = chat.messages
    [turn_grade] = call.generation.grades
    assert (turn_grade.source, turn_grade.score, turn_grade.verdict) == (
        GraderSource.EPISODE,
        0.25,
        GradeVerdict.NOT_REPORTED,
    )
    assert [entry.message.role for entry in chat.messages[:-1]] == ["system", "assistant", "tool", "assistant"]
    assert json.loads(pending.invalid_message_json) == followup
    assert wire_messages(chat)[-1] == followup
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
    assert call.generation.reward == 0.25
    assert json.loads(call.generation.reward_components_json) == {"shape": 0.1}
    assert reply.generation.reward is None
    assert reply.generation.reward_components_json is None
    assert chat.unanswered_request.prompt_token_ids == [1, 2, 3, 4, 5, 6, 7]
    assert rejected.unanswered_request.context_rejected
    assert rejected.unanswered_request.prompt_token_ids == [20, 21]
    assert json.loads(rejected.unanswered_request.request_options_json) == {"temperature": 0.25}
    [artifact] = stored.attempt.artifacts
    assert artifact.path == "/workspace/result.txt"
    assert ReadView(run_records_root(str(tmp_path))).resolve(artifact.uri) == b"42\n"


def test_archive_records_the_template_inputs_that_re_render_each_turn(tmp_path):
    """Reconstruct each request's prompt token IDs from the archived inputs."""
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(_ALPHABET)}, merges=[])),
        bos_token="<|begin_of_text|>",
        chat_template=MARIN_CHAT_TEMPLATE,
    )
    runner_kwargs = {"enable_thinking": True}
    task_kwargs = {"custom_instructions": "Answer tersely."}
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    options = {"tools": tools, "chat_template_kwargs": task_kwargs}
    merged = {**runner_kwargs, **task_kwargs}
    user = {"role": "user", "content": "go"}
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": '{"key": "a"}'}}
        ],
    }
    observation = {"role": "tool", "tool_call_id": "call-1", "content": "12"}
    answer = {"role": "assistant", "content": "42"}
    initial_text = tokenizer.apply_chat_template([user], tools=tools, add_generation_prompt=True, tokenize=False, **merged)
    followup_text = tokenizer.apply_chat_template(
        [user, call, observation], tools=tools, add_generation_prompt=True, tokenize=False, **merged
    )
    initial_ids = tokenizer.encode(initial_text, add_special_tokens=False)
    followup_ids = tokenizer.encode(followup_text, add_special_tokens=False)

    def step(turn, done, response_end, message_index, observations=()):
        return RolloutStep(
            turn, Transition(done=done, observations=observations), response_end, message_index, options
        )

    first = ModelTurn(call, tuple(initial_ids), (8,), (-0.1,), "tool_calls", text="", chat_template_arguments=merged)
    second = ModelTurn(answer, tuple(followup_ids), (9,), (-0.2,), "stop", text="42", chat_template_arguments=merged)
    conversation = ConversationRecord(
        (user, call, observation, answer),
        tuple(initial_ids),
        (8, 9),
        (1, 1, 1, 1),
        None,
        (
            step(first, False, 0, 1, (observation,)),
            step(second, True, 1, 3),
        ),
    )
    task = no_op_grader_task()
    rollout = TrainingRollout(
        task_id=task.id,
        messages=conversation.messages,
        prompt_token_ids=tuple(initial_ids),
        response_token_ids=(8, 9),
        loss_mask=conversation.loss_mask,
        logprobs=None,
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason="stop",
        conversations=(conversation,),
        rollout_id="rollout",
    )
    archive = RolloutArchive(str(tmp_path), "attempt", "run", runner_kwargs)
    task_row = task_input(lowered_task(task, verifier=True))
    try:
        archive.write_group((CompletedRollout(rollout, task_row, TrajectoryID("group", 0), "group", 0, 123),), BatchMetadata(4, "train"), {})
    finally:
        archive.close()
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    [chat] = record.conversations
    wire = wire_messages(chat)
    turns = [(index, entry) for index, entry in enumerate(chat.messages) if entry.generation is not None]
    for (index, entry), rendered in zip(turns, (initial_ids, followup_ids), strict=True):
        recorded_kwargs = chat_template_arguments(entry.generation)
        recorded_options = json.loads(entry.generation.request_options_json)
        replay = tokenizer.encode(
            tokenizer.apply_chat_template(
                wire[:index], tools=recorded_options["tools"], add_generation_prompt=True, tokenize=False, **recorded_kwargs
            ),
            add_special_tokens=False,
        )
        assert replay == entry.generation.prompt_token_ids == list(rendered)
