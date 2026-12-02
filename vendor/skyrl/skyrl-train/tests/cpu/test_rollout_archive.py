# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from finestore.reader import ReadView
from finestore.rl.rollouts import GradeVerdict, GraderSource, MessageRef, iter_rollouts, read_rollout, read_rollout_group
from finestore.rl.run_records import iter_evaluation_traces, read_evaluations, run_records_root
from omegaconf import OmegaConf
from rigging.grading import GradeFailure, GradeStatus
from rigging.task_errors import RetrySettings
from rolloutengine.models import (
    ConversationRecord,
    ModelRequest,
    ModelTurn,
    Prompt,
    RolloutContractError,
    RolloutStep,
    TaskRolloutSpec,
    Transition,
)
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import PackageSpec
from skyrl_gym.task_records import StepReward, TaskTransition
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _WholeTrajectoryAccumulator, _collect_evaluation_rollouts, _persist_evaluation
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch, TokenProvenance, TrajectoryID
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import GraderMachine, ResourceGroups, ScriptGrader
from taskcompendium.runtime.resources import inline_resource
from torchdata.stateful_dataloader import StatefulDataLoader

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


@pytest.mark.parametrize("phase", ["train", "eval"])
@pytest.mark.asyncio
async def test_worker_publishes_grader_evidence_before_buffer_admission(tmp_path, monkeypatch, phase):
    monkeypatch.setenv("ROLLOUT_TEST_CREDENTIAL", "sk-rolloutfixture0123456789abcdef")
    command = ("sh", "-c", 'echo report; echo "grader-diagnostic $SERVICE_API_KEY" >&2; exit 1')
    verifier_config = inline_resource("config.json", b'{"expected_answer": 42, "required": true}')
    task = text_task().model_copy(
        update={
            "resources": ResourceGroups(verifier=(verifier_config,)),
            "grader": ScriptGrader(
                placement=GraderMachine(
                    environment=SHELL_ENVIRONMENT.model_copy(
                        update={
                            "package_spec": PackageSpec(),
                            "environment_variables": {"SERVICE_API_KEY": "${ROLLOUT_TEST_CREDENTIAL}"},
                        }
                    )
                ),
                argv=command,
            ),
        }
    )
    task_row = task_input(lowered_task(task, verifier_backend="shellsim"), metric_class="archive_fixture")
    request = TaskRequestBatch(
        rows=(task_row,),
        trajectory_ids=(TrajectoryID("sample", 0),),
        batch_metadata=BatchMetadata(11, phase, "eval/" if phase == "eval" else None),
    )
    task_job = RolloutTask(RolloutLease("lease", 11, 12), {"uid": task.id, "input": task_row}, request)
    cfg = get_default_config().generator
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    worker = TaskRolloutWorker(
        cfg,
        WholeTaskProjection(cfg, SimpleNamespace(eos_token_id=99)),
        Model(),
        {"shellsim": ShellSimMachineFactory()},
        RetrySettings(),
        archive=archive,
        shutdown_timeout=5,
    )

    class RejectingBuffer:
        async def write_rollout(self, _lease, group):
            (rollout_id,) = group.trajectory_batch["rollout_ids"]
            record = read_rollout(str(tmp_path), attempt_id="attempt", rollout_id=rollout_id)
            assert record is not None
            # A masked rollout is already visible even if the buffer discards its payload.
            assert not any(group.trajectory_batch["loss_masks"][0])
            self.record = record

    writer = RejectingBuffer()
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
                    loader, worker, eval_config, 11, None, _WholeTrajectoryAccumulator([], []), pool
                )
            _persist_evaluation(eval_config, 11, None, rollouts, val_set_name=None)
            [task_result] = read_evaluations(str(tmp_path), attempt_id="attempt", step=11)
            assert len(task_result.answers) == 2
            record = read_rollout(str(tmp_path), attempt_id="attempt", rollout_id=task_result.answers[0].rollout_id)
            assert record is not None
            group = read_rollout_group(str(tmp_path), attempt_id="attempt", group_id=record.group_id)
            assert [member.repetition_index for member in group] == [0, 1]
            assert {member.rollout_id for member in group} == {answer.rollout_id for answer in task_result.answers}
            assert not list(iter_evaluation_traces(str(tmp_path), attempt_id="attempt"))
    finally:
        await worker.shutdown()

    assert record is not None
    if phase == "train":
        assert record.group_id == "lease"
        assert read_rollout_group(str(tmp_path), attempt_id="attempt", group_id=record.group_id) == [record]
    assert (record.step, record.phase) == (11, phase)
    [conversation] = record.conversations
    assert record.metrics["rollout_retries"] == 0.0
    [grade] = record.grades
    assert grade.source is GraderSource.TASK_VERIFIER and grade.message_ref is None
    assert (grade.status, grade.failure, grade.verdict) == (
        GradeStatus.INFRA_ERROR, GradeFailure.GRADER_EXIT, GradeVerdict.NOT_REPORTED
    )
    assert grade.scores == []
    assert grade.process.exit_code == 1
    assert grade.process.stdout.text == "report\n"
    assert grade.process.stderr.text == "grader-diagnostic [REDACTED]\n"
    assert not grade.process.stderr.truncated
    reply = conversation.messages[-1]
    assert reply.text == "sample response"
    assert conversation.tokens(reply.generation.prompt) == [1]
    assert conversation.tokens(reply.generation.response) == [2]
    view = ReadView(run_records_root(str(tmp_path)))
    assert TaskRolloutSpec.model_validate_json(view.resolve(record.task_config_uri)) == task_row.spec
    if phase == "eval":
        assert {member.task_config_uri for member in group} == {record.task_config_uri}


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned_prompt", [(1, 2, 3), (7, 8, 9)])
async def test_worker_archives_the_partial_rollout_before_propagating_a_fatal_model_error(tmp_path, pinned_prompt):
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
                raise RuntimeError("missing response")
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
        shutdown_timeout=5,
    )
    row = task_input(lowered_task(text_task(), "cat_count"))
    try:
        with pytest.raises(ExceptionGroup) as caught:
            await worker.run(TaskRequestBatch(rows=(row,)))
    finally:
        await worker.shutdown()
    [error] = caught.value.exceptions
    [record] = iter_rollouts(str(tmp_path), attempt_id="attempt")
    assert record.stop_reason == "error"
    assert record.failure.operation == "model"
    [chat] = record.conversations
    assert [message.text for message in chat.messages] == ["Question", "sample response", "Follow-up"]
    if pinned_prompt == (1, 2, 3):
        assert type(error) is RuntimeError and str(error) == "missing response"
        assert chat.unanswered_request.message_count == 3
        assert chat.tokens(chat.unanswered_request.prompt) == [1, 2, 3]
    else:
        assert isinstance(error, RolloutContractError)
        assert chat.unanswered_request is None


def test_archive_round_trips_turn_ranges_and_captured_file(tmp_path):
    prompt = {"role": "system", "content": "Follow the instructions"}
    reply = {"role": "assistant", "content": "calling a tool"}
    observation = {"role": "tool", "content": {"result": 42}}
    answer = {"role": "assistant", "content": "42"}
    followup = {"role": "user", "content": "Explain the result"}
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
        ModelTurn(answer, (1, 2, 3), (4,), (-0.2,), "stop"),
        Transition(done=False, observations=(followup,)),
        2,
        (prompt, reply, observation, answer),
        {**options, "temperature": 0},
    )
    conversation = ConversationRecord(
        (prompt, reply, observation, answer),
        (1,),
        (2, 3, 4),
        (1, 0, 1),
        None,
        (first, second),
        options,
        ModelRequest((prompt, reply, observation, answer, followup), options, prompt_token_ids=(1, 2, 3, 4, 5)),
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
    verdict = GradeResult(Outcome.GRADED, 0.75, passed=True)
    rollout = TrainingRollout(
        task_id=task.id,
        messages=conversation.messages,
        prompt_token_ids=(1,),
        response_token_ids=(2, 3, 4),
        loss_mask=(1, 0, 1),
        logprobs=None,
        grade=verdict,
        task_grade=verdict,
        group_grade=GradeResult(Outcome.GRADED, 0.5),
        stop_reason="stop",
        outputs={"/workspace/result.txt": b"42\n"},
        conversations=(conversation,),
        rollout_id="rollout",
    )
    archive = RolloutArchive(str(tmp_path), "attempt", "run")
    task_row = task_input(lowered_task(task, verifier_backend="shellsim"))
    completed = CompletedRollout(rollout, task_row, TrajectoryID("group", 0), "group", 0, 123)
    peer = replace(
        completed, rollout=replace(rollout, rollout_id="peer", outputs={}), trajectory_id=TrajectoryID("group", 1)
    )
    try:
        archive.write_group((peer, completed), BatchMetadata(4, "train"), {})
    finally:
        archive.close()
    stored = read_rollout(str(tmp_path), attempt_id="attempt", rollout_id="rollout")
    assert stored is not None
    assert [row.rollout_id for row in read_rollout_group(str(tmp_path), attempt_id="attempt", group_id="group")] == [
        "rollout",
        "peer",
    ]
    verdict, group_grade, turn_grade = stored.grades
    assert (verdict.source, verdict.scores, verdict.verdict) == (GraderSource.TASK_VERIFIER, [0.75], GradeVerdict.PASS)
    assert (group_grade.source, group_grade.scores) == (GraderSource.GROUP_GRADER, [0.5])
    assert (turn_grade.source, turn_grade.scores, turn_grade.message_ref) == (
        GraderSource.EPISODE,
        [0.25],
        MessageRef(conversation_index=0, message_index=1),
    )
    [chat] = stored.conversations
    assert chat.token_ids == [1, 2, 3, 4, 5]
    system, call, tool, reply, _ = chat.messages
    assert [message.role for message in chat.messages] == ["system", "assistant", "tool", "assistant", "user"]
    assert chat.tokens(call.generation.prompt) == [1]
    assert chat.tokens(reply.generation.prompt) == [1, 2, 3]
    assert chat.tokens(reply.generation.response) == [4]
    assert system.text == "Follow the instructions"
    assert call.generated_text == "<tool>calculator</tool>"
    assert json.loads(tool.payload_json)["content"] == {"result": 42}
    assert json.loads(chat.request_options(call.generation)) == options
    assert json.loads(chat.request_options(reply.generation)) == options | {"temperature": 0}
    assert chat.unanswered_request.message_count == 5
    assert chat.tokens(chat.unanswered_request.prompt) == [1, 2, 3, 4, 5]
    [artifact] = stored.artifacts
    assert artifact.path == "/workspace/result.txt"
    assert ReadView(run_records_root(str(tmp_path))).resolve(artifact.uri) == b"42\n"
