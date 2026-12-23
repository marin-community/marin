"""Task backend admission must use the composed launch configuration."""

from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf
from shellbox.backends.local.machine import SandboxUnavailable
from shellbox.machine import HostImage, MachineSpec, MachineStartupRefused, UnsupportedMachineSpec
from skyrl_train.rollouts.task_worker import machine_contexts
from skyrl_gym.rollout_specs import rollout_spec, shell_harness
from skyrl_train.dataset.tasks import source_row_task

from cloud.iris.launch_config import LaunchTopology
from cloud.iris.rl_config_translation import compose_skyrl_config, parse_rl_config


def composed_config(settings: dict):
    recipe = Path(__file__).resolve().parents[1] / "configs/qwen_megatron_smoke.yaml"
    raw = yaml.safe_load(recipe.read_text())
    raw["environment"] = {"task_sessions": settings}
    return compose_skyrl_config(
        parse_rl_config(raw), {}, LaunchTopology(num_nodes=1, gpus_per_node=8, gpu_variant="H100")
    ).config


@pytest.mark.asyncio
async def test_listed_local_backend_reaches_the_host_capability_check(monkeypatch):
    config = composed_config({"factory_order": ["local"]})
    monkeypatch.setattr("shellbox.backends.local.machine.sys.platform", "darwin")
    machines, _ = machine_contexts(config.environment.task_sessions)
    with pytest.raises(MachineStartupRefused) as refused:
        async with machines.allocate_machine(MachineSpec(HostImage())):
            pytest.fail("The host does not support Local")
    assert isinstance(refused.value.__cause__, SandboxUnavailable)


def test_local_options_alone_cannot_enable_the_backend():
    config = composed_config({"local": {"image_mode": "host_only"}})
    machines, _ = machine_contexts(config.environment.task_sessions)
    with pytest.raises(UnsupportedMachineSpec):
        machines.check(MachineSpec(HostImage()))


def test_evaluation_overrides_require_an_enabled_backend():
    config = composed_config({"factory_order": ["local"], "evaluation_backend_options": {"daytona": {}}})
    with pytest.raises(ValueError, match="no backend in the deployment order"):
        machine_contexts(config.environment.task_sessions)


@pytest.mark.parametrize(
    "key,error",
    [
        ("seed", "trainer.seed: the launch document sets it"),
        ("unknown_backend", "trainer.unknown_backend.*\\n.*Extra inputs"),
    ],
)
def test_empty_mapping_preserves_config_merge_contracts(key, error):
    recipe = Path(__file__).resolve().parents[1] / "configs/qwen_megatron_smoke.yaml"
    raw = yaml.safe_load(recipe.read_text())
    raw["trainer"][key] = {}
    with pytest.raises(ValueError, match=error):
        compose_skyrl_config(parse_rl_config(raw), {}, LaunchTopology(num_nodes=1, gpus_per_node=8, gpu_variant="H100"))


def test_empty_session_settings_preserve_published_limits_and_shell_timeout():
    recipe = Path(__file__).resolve().parents[1] / "configs/qwen_megatron_smoke.yaml"
    raw = yaml.safe_load(recipe.read_text())
    raw["environment"] = {"task_sessions": {"session": {}}}
    raw["context_budget"]["max_turns"] = 3
    raw["trajectory_runner"] = {"command_timeout": 17}
    config = compose_skyrl_config(
        parse_rl_config(raw), {}, LaunchTopology(num_nodes=1, gpus_per_node=8, gpu_variant="H100")
    ).config
    spec = source_row_task(
        {
            "env_class": "shellbox",
            "prompt": [{"role": "user", "content": "1 + 1?"}],
            "reward_model": {"ground_truth": "2"},
        },
        0,
        source_name="empty-session-merge",
        environment_configs=OmegaConf.to_container(config.environment.task_sessions, resolve=True),
    )

    assert spec.limits.max_turns == 3
    assert shell_harness(spec.harness).command_timeout == 17
    assert shell_harness(spec.harness).invalid_tool_call_retries == 0
    session = {**spec.limits.model_dump(), "task_session": "shellbox", "invalid_tool_call_retries": 2}
    assert shell_harness(rollout_spec(spec.task, session).harness).invalid_tool_call_retries == 2
