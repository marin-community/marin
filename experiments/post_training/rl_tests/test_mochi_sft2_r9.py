# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections import Counter

import pytest
from marin.rl.skyrl import validate_megatron_geometry
from omegaconf import OmegaConf
from rigging.task_errors import TRIAL_TIMEOUT_ERROR, ErrorIdentity, RetryDisposition, RetrySettings, retry_delay
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from skyrl_gym.rollout_specs import is_shell_harness, shell_harness
from skyrl_train.config.rollout_validation import FAMILY_COLUMN, BatchPolicy
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, _canonical_task_prompt
from skyrl_train.error_treatment import ErrorTreatment
from skyrl_train.rollouts.buffer import RolloutBuffer, RolloutBufferConfig
from skyrl_train.rollouts.loader import PromptLoader, PromptLoaderState, SeededPasses
from skyrl_train.task_error_handling import ErrorHandlingConfig, effective_failure_treatment

from experiments.post_training.mochi_rl import MOCHI


@pytest.fixture
def preset():
    return MOCHI.by_name["mochi-sft2-rl-r9"]


def test_r9_scales_checkpoint_compatible_training_without_resizing_rollouts(preset):
    baseline = MOCHI.by_name["big-mochi"].recipe
    old_layout = baseline.layout
    new_layout = preset.recipe.layout
    old_plan = old_layout.workload.plan
    new_plan = new_layout.workload.plan
    geometry = new_layout.megatron
    assert geometry == old_layout.megatron
    assert baseline.config.trainer.policy.megatron_config.optimizer_checkpoint_sharding_type == "dp_reshardable"
    assert preset.recipe.config.trainer.policy.megatron_config.optimizer_checkpoint_sharding_type == "dp_reshardable"
    assert old_plan.policy_num_nodes == 16 and new_plan.policy_num_nodes == 32
    assert old_plan.inference_config() == new_plan.inference_config()
    assert new_plan.num_nodes == 64 and new_layout.role_topology is None
    validate_megatron_geometry(geometry, role="policy", num_gpus=new_plan.policy_num_nodes * new_plan.gpus_per_node)
    old_workers = baseline.config.trajectory_runner.rollout_workers
    new_workers = preset.recipe.config.trajectory_runner.rollout_workers
    assert (new_workers.num_workers, new_workers.cpus_per_worker) == (
        old_workers.num_workers,
        old_workers.cpus_per_worker,
    )
    assert new_workers.placement == "spread"


@pytest.mark.parametrize(("preset_name", "attempt_timeout"), [("mochi-sft2-rl-r9", 9000), ("mochi-sft2-rl-r12", 1800)])
@pytest.mark.parametrize(
    ("family", "dataset"),
    [
        ("calibforge", "smartie-calibforge-rebuilt"),
        ("lean", "GoedelLM:RL_dataset_V2/lean4_revision"),
        ("polaris", "POLARIS-Project/Polaris-Dataset-53K"),
        ("reasoning_gym", "nvidia/Nemotron-RL-Ultra-Training-Blends"),
        ("swe_rebench", "ibragim-bad/SWE-rebench-V2.1"),
        ("systemverilog", "AI-Institute-BSC/SystemVerilog-RL-12k"),
    ],
)
def test_canonical_trial_has_one_fail_closed_deadline(preset_name, attempt_timeout, family, dataset):
    preset = MOCHI.by_name[preset_name]
    defaults = get_default_config()
    OmegaConf.set_struct(defaults, False)
    composed = OmegaConf.merge(defaults, preset.recipe.config.to_skyrl())
    sessions = OmegaConf.to_container(composed.environment.task_sessions, resolve=True)
    task = arithmetic_task()
    task = task.model_copy(update={"source": task.source.model_copy(update={"dataset": dataset})})
    stored = _canonical_task_prompt(
        {FAMILY_COLUMN: family, TASK_SPEC_COLUMN: task.model_dump_json()}, 0, environment_configs=sessions
    )
    spec = TaskRolloutSpec.from_artifact(stored[TASK_ROLLOUT_COLUMN])
    worker_overrides = dict(sessions["task_spec"]["by_dataset"].get(dataset, {}))
    assert worker_overrides.keys() <= {"max_turns", "max_tokens"}
    worker_overrides.pop("max_tokens", None)
    limits = spec.limits.model_copy(update=worker_overrides)

    assert limits.attempt_timeout == attempt_timeout
    assert limits.model_turn_timeout is None
    assert limits.tool_turn_timeout is None
    assert limits.total_turn_timeout is None
    assert limits.verifier_timeout is None
    if is_shell_harness(spec.harness):
        assert shell_harness(spec.harness).command_timeout is None
    else:
        assert spec.harness == "pi"
        assert sessions["agent_harnesses"]["pi"]["setup_timeout"] is None
    handling = ErrorHandlingConfig.from_mapping(composed.generator.error_handling)
    assert effective_failure_treatment(TRIAL_TIMEOUT_ERROR, handling) is ErrorTreatment.ZERO
    timeout = ErrorIdentity(exception_type=TRIAL_TIMEOUT_ERROR, retry_disposition=RetryDisposition.TRANSIENT)
    assert retry_delay(timeout, RetrySettings.model_validate(sessions["retry"]), 0) is None


def test_resume_relowers_saved_prompts_with_current_trial_limits():
    task = arithmetic_task()

    def lowered(preset_name):
        preset = MOCHI.by_name[preset_name]
        defaults = get_default_config()
        OmegaConf.set_struct(defaults, False)
        config = OmegaConf.merge(defaults, preset.recipe.config.to_skyrl())
        sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
        prompt = _canonical_task_prompt(
            {FAMILY_COLUMN: "polaris", TASK_SPEC_COLUMN: task.model_dump_json()}, 0, environment_configs=sessions
        )
        return {"uid": "0", **prompt}

    class Prompts(list):
        def uid(self, index):
            return self[index]["uid"]

        def collate_fn(self, rows):
            return rows

    old_prompt = lowered("mochi-sft2-rl-r9")
    loader = PromptLoader(
        Prompts([lowered("mochi-sft2-rl-r12")]),
        SeededPasses(1, seed=0, shuffle=False),
        batch_size=1,
        minimum_pool_size=1,
        max_stale_retries=1,
        max_unusable_groups=3,
    )
    loader.load_state_dict(PromptLoaderState({"epoch": 0, "position": 0}, [old_prompt]))
    restored = loader.next_prompt(live=set())
    assert restored["uid"] == old_prompt["uid"]
    assert TaskRolloutSpec.from_artifact(restored[TASK_ROLLOUT_COLUMN]).limits.attempt_timeout == 1800


@pytest.mark.asyncio
async def test_r9_can_start_a_second_quota_for_slow_sources_while_first_is_pending(preset):
    settings = preset.recipe.config.trainer.rollout_buffer
    size = preset.recipe.layout.workload.plan.train_batch_size
    groups = preset.batch_mix.groups(size, set(preset.batch_mix.shares))
    buffer = RolloutBuffer(
        RolloutBufferConfig(
            batch_size=size,
            max_in_flight=settings.max_in_flight,
            max_staleness_steps=settings.max_staleness_steps,
            dispatch_batches=settings.dispatch_batches,
            batch_policy=BatchPolicy(settings.batch_policy),
            dynamic_sampling=None,
            max_candidate_groups=None,
            groups_per_family=groups,
        )
    )
    async with asyncio.timeout(2):
        await buffer.publish(1)
        first = [await buffer.acquire_lease() for _ in range(size)]
        second = [await buffer.acquire_lease() for _ in range(size)]
    assert Counter(lease.family for lease in first) == groups
    assert Counter(lease.family for lease in second) == groups
    assert {lease.batch_id for lease in first} == {1}
    assert {lease.batch_id for lease in second} == {2}
