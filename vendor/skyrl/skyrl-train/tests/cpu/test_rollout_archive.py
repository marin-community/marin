# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
from finestore.reader import ReadView
from finestore.rl.rollouts import GradeVerdict, iter_rollouts, read_rollout
from finestore.rl.run_records import iter_evaluation_traces, read_evaluations, run_records_root
from omegaconf import OmegaConf
from rigging.grading import GradeFailure, GradeStatus
from rigging.task_errors import RetrySettings
from rolloutengine.models import ConversationRecord, ModelTurn, RolloutStep, Transition
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import PackageSpec
from skyrl_gym.task_records import StepReward
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _EvaluationRollouts, _persist_evaluation
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch, TokenProvenance, TrajectoryID
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import GraderMachine, ScriptGrader

from tests.cpu.task_specs import SHELL_ENVIRONMENT, lowered_task, task_input, text_task


class Model:
    async def generate(self, _request):
        return {
            "token_provenance": TokenProvenance.ENGINE,
            "prompt_ids": [[1]],
            "response_ids": [[2]],
            "assistant_messages": [{"role": "assistant", "content": "sample response"}],
            "response_logprobs": [[-0.5]],
            "stop_reasons": ["stop"],
        }


@pytest.mark.parametrize("phase", ["train", "eval"])
@pytest.mark.asyncio
async def test_worker_publishes_grader_evidence_before_buffer_admission(tmp_path, phase):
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
            batch = await worker.run(request)
            (rollout_id,) = batch["rollout_ids"]
            record = read_rollout(str(tmp_path), attempt_id="attempt", rollout_id=rollout_id)
            eval_config = OmegaConf.create(
                {
                    "runtime": {"attempt_id": "attempt"},
                    "trainer": {"export_path": str(tmp_path), "dump_eval_results": True},
                }
            )
            _persist_evaluation(
                eval_config,
                11,
                None,
                _EvaluationRollouts(
                    batch=batch,
                    uids=[task.id],
                    metadata=[task_row.metadata],
                    ordinals=[0],
                    example_prompt=[],
                    example_batch=batch,
                ),
                val_set_name=None,
            )
            [task_result] = read_evaluations(str(tmp_path), attempt_id="attempt", step=11)
            [answer] = task_result.answers
            assert answer.rollout_id == rollout_id
            assert not list(iter_evaluation_traces(str(tmp_path), attempt_id="attempt"))
    finally:
        await worker.shutdown()

    assert record is not None
    group_id = "lease" if phase == "train" else "sample"
    assert (record.group_id, record.policy_step, record.phase) == (group_id, 11, phase)
    assert list(iter_rollouts(str(tmp_path), attempt_id="attempt", group_id=group_id)) == [record]
    [conversation] = record.conversations
    assert record.metrics["rollout_retries"] == 0.0
    grade = record.task_grade
    assert (grade.status, grade.failure, grade.verdict) == (
        GradeStatus.INFRA_ERROR, GradeFailure.GRADER_EXIT, GradeVerdict.NOT_REPORTED
    )
    assert grade.scores == []
    assert grade.process.exit_code == 1
    assert grade.process.stdout.text == "report\n"
    assert grade.process.stderr.text == "grader-diagnostic\n"
    assert not grade.process.stderr.truncated
    assert conversation.turns[0].response.text == "sample response"
    assert conversation.turn_prompt_token_ids(0) == [1]
    assert conversation.turn_response_token_ids(0) == [2]
    assert json.loads(record.task_config_json)["task"]["grader"]["argv"] == list(command)


def test_archive_round_trips_turn_ranges_and_captured_file(tmp_path):
    prompt = {"role": "system", "content": "Follow the instructions"}
    reply = {"role": "assistant", "content": "calling a tool"}
    observation = {"role": "tool", "content": {"result": 42}}
    answer = {"role": "assistant", "content": "42"}
    options = {"tools": [{"name": "calculator"}]}
    first = RolloutStep(
        ModelTurn(reply, (1,), (2,), (-0.1,), "tool_calls"),
        Transition(
            done=False, observations=(observation,), data=StepReward(grade=GradeResult(Outcome.GRADED, 0.25))
        ),
        0,
        (prompt, reply),
        options,
    )
    second = RolloutStep(
        ModelTurn(answer, (1, 2, 3), (4,), (-0.2,), "stop"),
        Transition(done=True),
        2,
        (prompt, reply, observation, answer),
        {**options, "temperature": 0},
    )
    conversation = ConversationRecord(
        (prompt, reply, observation, answer), (1,), (2, 3, 4), (1, 0, 1), None, (first, second), options
    )
    task = text_task()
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
    completed = CompletedRollout(
        rollout, task_input(lowered_task(task)), TrajectoryID("group", 0), 0, 123,
    )
    try:
        archive.write_group((completed,), BatchMetadata(4, "train"), {}, None)
    finally:
        archive.close()
    stored = read_rollout(str(tmp_path), attempt_id="attempt", rollout_id="rollout")
    assert stored is not None
    assert (stored.task_grade.scores, stored.task_grade.verdict) == ([0.75], GradeVerdict.PASS)
    assert stored.group_grade.scores == [0.5]
    [chat] = stored.conversations
    assert chat.token_ids == [1, 2, 3, 4]
    assert chat.turn_prompt_token_ids(0) == [1]
    assert chat.turn_prompt_token_ids(1) == [1, 2, 3]
    assert chat.turn_response_token_ids(1) == [4]
    assert chat.initial_messages[0].text == "Follow the instructions"
    assert json.loads(chat.turns[0].observations[0].payload_json)["content"] == {"result": 42}
    assert chat.turns[0].grade.scores == [0.25]
    assert json.loads(chat.turn_options(0)) == options
    assert json.loads(chat.turn_options(1)) == options | {"temperature": 0}
    [artifact] = stored.artifacts
    assert artifact.path == "/workspace/result.txt"
    assert ReadView(run_records_root(str(tmp_path))).resolve(artifact.uri) == b"42\n"
