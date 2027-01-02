# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
from omegaconf import OmegaConf
from rigging.task_errors import TRIAL_TIMEOUT_ERROR, ErrorIdentity
from rolloutengine.models import SETUP_COMPLETED_METRIC, TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, _canonical_task_prompt
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_error_handling import ErrorHandlingConfig
from skyrl_train.task_errors import TIMED_OUT_DIAGNOSTIC
from skyrl_train.task_inputs import TaskInput, TrajectoryMetadata
from skyrl_train.trajectory_runners.types import TaskRequestBatch
from taskcompendium.grading_result import GradeResult, Outcome
from transformers import PreTrainedTokenizerBase

from experiments.post_training.mochi_rl import MOCHI


@pytest.mark.parametrize(
    ("family", "dataset", "loss_mask", "logprobs"),
    [
        ("swe_rebench", "ibragim-bad/SWE-rebench-V2.1", (1, 1), (-0.2, -0.3)),
        ("systemverilog", "AI-Institute-BSC/SystemVerilog-RL-12k", (0, 0), None),
    ],
)
def test_mochi_trial_timeout_excludes_rollout_from_loss_and_baseline(family, dataset, loss_mask, logprobs):
    preset = MOCHI.by_name["mochi-sft2-rl-r15"]
    defaults = get_default_config()
    OmegaConf.set_struct(defaults, False)
    config = OmegaConf.merge(defaults, preset.recipe.config.to_skyrl())
    sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
    task = arithmetic_task()
    task = task.model_copy(update={"source": task.source.model_copy(update={"dataset": dataset})})
    row = _canonical_task_prompt(
        {FAMILY_COLUMN: family, TASK_SPEC_COLUMN: task.model_dump_json()}, 0, environment_configs=sessions
    )
    spec = TaskRolloutSpec.from_artifact(row[TASK_ROLLOUT_COLUMN])
    task_input = TaskInput(spec, TrajectoryMetadata(uid="deadline", metric_class="taskcompendium"))
    request = TaskRequestBatch(rows=(task_input, task_input), sampling_params={"logprobs": 0})
    passing = TrainingRollout(
        task_id=task.id,
        messages=(),
        prompt_token_ids=(1,),
        response_token_ids=(2, 3),
        loss_mask=(1, 1),
        logprobs=(-0.2, -0.3),
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason="stop",
    )
    expired = replace(
        passing,
        loss_mask=loss_mask,
        logprobs=logprobs,
        grade=GradeResult(Outcome.UNAVAILABLE, None),
        stop_reason="error",
        metrics={SETUP_COMPLETED_METRIC: 1.0},
        failure=ErrorIdentity(
            exception_type=TRIAL_TIMEOUT_ERROR,
            operation="attempt",
            diagnostics={TIMED_OUT_DIAGNOSTIC: True},
        ),
    )
    projection = WholeTaskProjection(
        config.generator,
        PreTrainedTokenizerBase(),
        error_handling=ErrorHandlingConfig.from_mapping(config.generator.error_handling),
    )

    batch = projection.project([expired, passing], request)

    assert batch["loss_masks"] == [[0, 0], [1, 1]]
    assert batch["exclude_from_baseline"] == [True, False]
    assert batch["rewards"] == [0.0, 1.0]
