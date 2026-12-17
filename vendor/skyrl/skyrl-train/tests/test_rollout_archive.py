# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import asynccontextmanager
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
    iter_rollout_conversations,
    iter_rollouts,
    read_rollout,
    read_rollout_conversation,
    read_rollout_group,
)
from finestore.rl.run_records import EVAL_ONLY_STEP, iter_evaluation_traces, read_evaluations, run_records_root
from finestore.rl.task_health import ATTEMPT_RECEIPTS_DIRECTORY
from omegaconf import OmegaConf
from rigging.task_errors import RetrySettings
from rolloutengine import engine as rollout_engine
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import (
    ATTEMPT_SECONDS_METRIC,
    ConversationRecord,
    ModelRequest,
    ModelTurn,
    Prompt,
    RolloutStep,
    TaskGradeSource,
    Transition,
)
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import PackageSpec
from skyrl_gym.task_records import StepReward, TaskTransition
from skyrl_train.batch_assembly import BatchPlan, assemble_rank_slice
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _WholeTrajectoryAccumulator, _collect_evaluation_rollouts, _persist_evaluation
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.rollouts import task_worker
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask, RowFacts
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.task_projections import MASKED_TOKEN_ID, StepTaskProjection, WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.trajectory_runners.model_clients import DirectModelClient, REASONING_VIOLATIONS_KEY
from skyrl_train.trajectory_runners.trajectory_processing import prepare_trajectory_request
from skyrl_train.trajectory_runners.types import (
    BatchFields,
    BatchMetadata,
    ERROR_IDENTITIES_KEY,
    RESPONSE_POLICY_STEPS_KEY,
    TaskRequestBatch,
    TokenProvenance,
    TrajectoryID,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import GraderMachine, ReasoningMarkupPolicy, ScriptGrader
from torchdata.stateful_dataloader import StatefulDataLoader
from verifyit.reasoning_markup import ReasoningViolation
from verifyit.spec import ExactSpec

from tests.cpu.task_specs import SHELL_ENVIRONMENT, lowered_task, task_input, text_task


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


@asynccontextmanager
async def rollout_worker(model=None, projection=WholeTaskProjection, *, config=None, retry_settings=None, **kwargs):
    cfg = get_default_config().generator if config is None else config
    worker = TaskRolloutWorker(
        cfg,
        projection(cfg, SimpleNamespace(eos_token_id=99)),
        Model() if model is None else model,
        ShellboxContext(),
        retry_settings or RetrySettings(),
        shutdown_timeout=5,
        **kwargs,
    )
    try:
        yield worker
    finally:
        await worker.shutdown()


def graded_text_task(name="task", *, expected="sample response", **kwargs):
    grader = verifyit_package(ExactSpec(expected=(expected,))).grader
    return text_task(name, **kwargs).model_copy(update={"grader": grader})


class MalformedTopKModel(Model):
    async def generate(self, request):
        output = await super().generate(request)
        if any(message["role"] == "user" and "Wrong answer" in message["content"] for message in request["prompts"][0]):
            # Two top-K records for a one-token reply pass through the model client to projection.
            output.update(student_topk_indices=[[[2], [2]]], behavior_topk_logprobs=[[[-0.5], [-0.5]]])
        return output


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
async def test_worker_masks_model_and_contract_errors_and_archives_partial_rollout(tmp_path, pinned_prompt):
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

    row = task_input(lowered_task(text_task(), "cat_count"))
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    async with rollout_worker(FailingModel(), sessions={"cat_count": Episode}, archive=archive) as worker:
        batch = await worker.run(TaskRequestBatch(rows=(row,)))
    assert batch["exclude_from_baseline"] == [True]
    assert not any(batch["loss_masks"][0])
    (failure,) = batch[ERROR_IDENTITIES_KEY]
    assert failure.exception_type == ("RuntimeError" if pinned_prompt == (1, 2, 3) else "RolloutContractError")
    ((kind, (count, trace)),) = GeneratedWork.from_batch(batch).errors.items()
    assert (kind, count) == (failure.exception_type, 1)
    assert trace
    [record] = iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    assert record.attempt.stop_reason == "error"
    assert record.attempt.failure.operation == "model"
    [chat] = record.conversations
    assert [entry.message.content for entry in chat.messages] == [
        "Question", "sample response", "Follow-up"
    ]
    if pinned_prompt == (1, 2, 3):
        assert chat.unanswered_request.prompt_token_ids == [1, 2, 3]
        diagnostics = json.loads(record.attempt.failure.diagnostics_json)
        assert diagnostics["error"] == "missing response"
        assert "The second model request produced no response." in trace
    else:
        assert chat.unanswered_request is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "exception_type"),
    [("preflight", TypeError), ("prepare", TypeError), ("advance", AttributeError), ("grade", AssertionError)],
)
async def test_worker_masks_harness_and_grader_exceptions(monkeypatch, operation, exception_type):
    class Episode:
        def __init__(self, _spec, _machine):
            pass

        async def prepare(self):
            if operation == "prepare":
                raise exception_type("fixture harness error")
            return Prompt(({"role": "user", "content": "Question"},), {}, (1,))

        async def advance(self, _turn):
            if operation == "advance":
                raise exception_type("fixture harness error")
            return TaskTransition(True)

        async def close(self):
            pass

    if operation == "grade":
        grade_rollout = rollout_engine._grade_rollout

        async def fail_grader(spec, *args, **kwargs):
            if spec.task.id != "healthy":
                raise exception_type("fixture grader error")
            return await grade_rollout(spec, *args, **kwargs)

        monkeypatch.setattr(rollout_engine, "_grade_rollout", fail_grader)
    elif operation == "preflight":
        check = RolloutEngine.check

        def fail_preflight(engine, spec):
            if spec.task.id != "healthy":
                raise exception_type("fixture harness preflight error")
            check(engine, spec)

        monkeypatch.setattr(RolloutEngine, "check", fail_preflight)

    if operation == "grade":
        row = task_input(lowered_task(graded_text_task()))
    else:
        row = task_input(lowered_task(text_task(), "cat_count"))
    healthy = task_input(lowered_task(graded_text_task("healthy")))
    async with rollout_worker(sessions={"cat_count": Episode}) as worker:
        batch = await worker.run(TaskRequestBatch(rows=(row, healthy)))
    failure = batch[ERROR_IDENTITIES_KEY][0]
    expected = "prepare" if operation == "preflight" else operation
    assert (failure.exception_type, failure.operation) == (exception_type.__name__, expected)
    assert batch["exclude_from_baseline"] == [True, False]
    assert batch["loss_masks"] == [[0], [1]]
    assert _generated_error_counts(batch) == {exception_type.__name__: 1}


def _generated_error_counts(batch):
    return {kind: count for kind, (count, _) in GeneratedWork.from_batch(batch).errors.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["archive", "task_health"])
@pytest.mark.parametrize("permanent", [False, True])
async def test_evidence_write_retries_preserve_or_mask_the_affected_row(tmp_path, monkeypatch, location, permanent):
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    owner, method = (archive, "write_group") if location == "archive" else (task_worker, "write_attempt_receipts")
    write = getattr(owner, method)
    attempts = 0

    def fail_write(*args):
        nonlocal attempts
        attempts += 1
        if permanent or attempts < 3:
            raise OSError("fixture write failure")
        return write(*args)

    monkeypatch.setattr(owner, method, fail_write)
    task = graded_text_task(prompt="Wrong answer").model_copy(update={"tags": ("agentic",)})
    rows = (task_input(lowered_task(task)),)
    if location == "task_health":
        rows += (task_input(lowered_task(graded_text_task("untagged"))),)
    overlap = location == "archive" and permanent
    model = MalformedTopKModel() if overlap else Model()
    async with rollout_worker(model, archive=archive, task_health_export=str(tmp_path)) as worker:
        batch = await worker.run(TaskRequestBatch(rows=rows))

    assert attempts == 3
    assert batch["exclude_from_baseline"] == [permanent] + [False] * (len(rows) - 1)
    if permanent:
        failure = batch[ERROR_IDENTITIES_KEY][0]
        assert (failure.exception_type, failure.operation) == ("OSError", location)
        assert batch["loss_masks"][0] == [0]
        expected = {"OSError": 1}
        if overlap:
            assert batch["rollout_ids"] == [None]
            assert batch["response_ids"] == [[MASKED_TOKEN_ID]]
            expected["RolloutContractError"] = 1
        assert _generated_error_counts(batch) == expected
    else:
        assert not batch.get(ERROR_IDENTITIES_KEY)
        if location == "archive":
            assert len(list(iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt"))) == 1
        else:
            assert len(list((tmp_path / ATTEMPT_RECEIPTS_DIRECTORY).glob("*.jsonl"))) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("projection", "keyed"),
    [
        pytest.param(WholeTaskProjection, False, id="unkeyed"),
        pytest.param(StepTaskProjection, True, id="per-step"),
    ],
)
async def test_retry_archive_failure_keeps_rollout_ids_aligned(tmp_path, projection, keyed):
    disconnected_prompt = "Disconnected"

    class UnreliableModel(MalformedTopKModel):
        async def generate(self, request):
            if any(
                message["role"] == "user" and message["content"] == disconnected_prompt
                for message in request["prompts"][0]
            ):
                raise ConnectionError("Serving connection closed")
            return await super().generate(request)

    class UnreliableArchive(RolloutArchive):
        def write_group(self, completed, metadata, sampling):
            if any(item.rollout.task_id == "disconnected" for item in completed):
                raise OSError("Archive write failed after disconnect")
            super().write_group(completed, metadata, sampling)

    rows = tuple(
        task_input(lowered_task(graded_text_task(name, prompt=prompt, expected=expected)))
        for name, prompt, expected in (
            ("first", "First", "sample response"),
            ("disconnected", disconnected_prompt, "sample response"),
            ("masked", "Wrong answer", "other response"),
            ("last", "Last", "sample response"),
        )
    )
    ids = tuple(TrajectoryID(row.spec.task.id, 0) for row in rows) if keyed else None
    archive = UnreliableArchive(str(tmp_path), "attempt", "run")
    async with rollout_worker(UnreliableModel(), projection, retry_settings=RetrySettings(max_retries=1), archive=archive) as worker:
        batch = await worker.run(TaskRequestBatch(rows=rows, trajectory_ids=ids))

    records = {
        row.attempt.task_id: row.attempt
        for row in iter_rollouts(run_records_root(str(tmp_path)), attempt_id="attempt")
    }
    assert set(records) == {"first", "masked", "last"}
    assert batch["rollout_ids"] == [
        records["first"].rollout_id,
        None,
        records["masked"].rollout_id,
        records["last"].rollout_id,
    ]
    assert batch["loss_masks"] == [[1], [0], [0], [1]]
    assert batch["exclude_from_baseline"] == [False, True, True, False]
    plan = BatchPlan(
        global_step=1,
        uids=tuple(row.spec.task.id for row in rows),
        facts=(RowFacts.from_batch(batch),),
        fields=BatchFields.from_batch(batch),
        rollout_staleness=None,
        num_experts=None,
    )
    training_input = assemble_rank_slice(
        plan, (0,), (batch,), range(len(rows)), pad_token_id=0, algorithm=get_default_config().trainer.algorithm
    )
    assert training_input["loss_mask"].tolist() == [[1], [0], [0], [1]]
    assert batch[ERROR_IDENTITIES_KEY][1].operation == "archive"
    assert records["masked"].failure.operation == "projection"
    assert records["masked"].outcome.status == GradeStatus.INFRA_ERROR
    assert records["masked"].outcome.reward is None
    assert any(grade.score == 0.0 for grade in records["masked"].grades)
    assert _generated_error_counts(batch) == {"ConnectionError": 1, "OSError": 1, "RolloutContractError": 1}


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

    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    async with rollout_worker(
        DirectModelClient(UnavailableEngine()), retry_settings=RetrySettings(max_retries=0), archive=archive
    ) as worker:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(text_task())),)))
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

    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    async with rollout_worker(MalformedModel(), archive=archive) as worker:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(graded_text_task())),)))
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

    task = graded_text_task().model_copy(update={"reasoning_markup": ReasoningMarkupPolicy.REJECT})
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    async with rollout_worker(InvalidReasoningModel(), archive=archive) as worker:
        await worker.generate(TaskRequestBatch(rows=(task_input(lowered_task(task)),)))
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
    assert (verdict.source, verdict.score, verdict.verdict) == (GraderSource.TASK_GRADING, 3.0, GradeVerdict.PASS)
    assert (verdict.score_min, verdict.score_max) == (1.0, 5.0)
    assert (group_grade.source, group_grade.score) == (GraderSource.GROUP_GRADER, 0.5)
    assert stored.attempt.outcome.reward == group_grade.score
    chat, rejected = stored.conversations
    assert read_rollout_conversation(records_uri, attempt_id="attempt", rollout_id="rollout", conversation_index=1) == rejected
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
