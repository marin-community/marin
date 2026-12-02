# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest
from finestore.rl.rollouts import iter_rollout_summaries, iter_rollouts, read_rollout
from finestore.rl.run_records import iter_evaluation_traces, read_evaluations
from omegaconf import OmegaConf
from rigging.task_errors import RetrySettings
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import PackageSpec
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluate import _EvaluationRollouts, _persist_evaluation
from skyrl_train.rollouts.archive import RolloutArchive
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch, TokenProvenance, TrajectoryID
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
            "response_policy_steps": [np.array([11], dtype=np.int32)],
        }


@pytest.mark.parametrize(
    "phase, redact_fields",
    [
        ("train", ()),
        ("train", ("metrics.rollout_retries",)),
        ("eval", ("prompt.messages", "verification_result", "metrics")),
    ],
)
@pytest.mark.asyncio
async def test_worker_publishes_grader_and_training_evidence_before_buffer_admission(tmp_path, phase, redact_fields):
    task = text_task().model_copy(
        update={
            "grader": ScriptGrader(
                placement=GraderMachine(
                    environment=SHELL_ENVIRONMENT.model_copy(update={"package_spec": PackageSpec()})
                ),
                argv=("sh", "-c", "echo report; echo grader-diagnostic >&2; exit 1"),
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
    archive = RolloutArchive(str(tmp_path), "attempt", "run", redact_fields)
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
                    "generator": {"trajectory_retention": {"redact_fields": redact_fields}},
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
    [summary] = iter_rollout_summaries(str(tmp_path), attempt_id="attempt")
    group_id = "lease" if phase == "train" else "sample"
    assert (summary.rollout_id, summary.group_id, summary.policy_step) == (record.rollout_id, group_id, 11)
    assert list(iter_rollouts(str(tmp_path), attempt_id="attempt", group_id=group_id)) == [record]
    [conversation] = record.conversations
    [training] = record.training_rows
    if "metrics" in redact_fields:
        assert record.metrics_json is None
    else:
        expected_retries = "[REDACTED]" if "metrics.rollout_retries" in redact_fields else 0.0
        assert json.loads(record.metrics_json)["rollout_retries"] == expected_retries
    if any(field.startswith("metrics") for field in redact_fields):
        assert record.group_metrics_json is None
        assert "env_metrics" not in json.loads(training.fields_json)
    else:
        assert record.group_metrics_json is not None
        assert json.loads(training.fields_json)["env_metrics"]["rollout_retries"] == 0.0
    if "verification_result" in redact_fields:
        assert not record.grades
        assert "grader-diagnostic" not in record.model_dump_json()
        assert conversation.messages_json is None and training.response_token_ids is None
        assert "grader" not in json.loads(record.task_config_json)["task"]
    else:
        [grade] = record.grades
        assert (grade.outcome, grade.failure, grade.exit_code) == ("infra_error", "grader_exit", 1)
        assert grade.stdout == "report\n"
        assert grade.stderr == "grader-diagnostic\n"
        assert not grade.stderr_truncated
        assert json.loads(conversation.messages_json)[-1]["content"] == "sample response"
        assert training.response_token_ids == [2]
        assert training.loss_mask == [0]
        [policy_steps] = [entry for entry in training.arrays if entry.name == "rollout_policy_steps"]
        assert np.frombuffer(policy_steps.data, dtype=policy_steps.dtype).tolist() == [11]
        assert json.loads(record.task_config_json)["task"]["grader"]["argv"][0] == "sh"
