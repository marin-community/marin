"""Task backend admission must use the composed launch configuration."""

import asyncio
import base64
import json
import tempfile
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf
from shellbox.backends.local.machine import MachineAdmission, SandboxUnavailable, local_admission_pools
from shellbox.machine import Backend
from marinskyrl.task_machine_factories import local_admission_limit, task_machine_factories
from skyrl_gym.rollout_specs import shell_harness
from skyrl_train.dataset.tasks import source_row_task

from cloud.iris.launch_config import LaunchTopology
from cloud.iris.rl_config_translation import compose_skyrl_config, parse_rl_config


@pytest.fixture(autouse=True)
def node_memory(monkeypatch):
    monkeypatch.setattr("marinskyrl.task_machine_factories._node_memory_mb", lambda: 16384)


def test_local_admission_rejects_an_unresolved_reservation():
    with pytest.raises(ValueError, match="positive task-machine memory reservation"):
        local_admission_limit(OmegaConf.create({"task_spec": {"task_machine_by_backend": {}}}))


def composed_config(settings: dict):
    recipe = Path(__file__).resolve().parents[1] / "configs/qwen_megatron_smoke.yaml"
    raw = yaml.safe_load(recipe.read_text())
    raw["environment"] = {"task_sessions": settings}
    return compose_skyrl_config(
        parse_rl_config(raw), {}, LaunchTopology(num_nodes=1, gpus_per_node=8, gpu_variant="H100")
    ).config


@pytest.mark.asyncio
async def test_local_admission_uses_the_task_sessions_reservation(monkeypatch, tmp_path):
    sessions = OmegaConf.create({
        "local": {},
        "task_spec": {"task_machine_by_backend": {"local": {"memory_mb": 4096}}},
    })
    monkeypatch.setattr("marinskyrl.task_machine_factories._node_memory_mb", lambda: 16384)
    monkeypatch.setattr(
        "marinskyrl.task_machine_factories.LocalMachineFactory",
        lambda **settings: MachineAdmission(settings["max_concurrent_machines"], tmp_path),
    )
    admission = task_machine_factories(sessions)[Backend.LOCAL]
    first = await admission.acquire()
    second = await admission.acquire()
    queued = asyncio.create_task(admission.acquire())
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(queued), timeout=0.02)
        admission.release(first)
        first = None
        granted = await asyncio.wait_for(queued, timeout=1)
        assert granted is not None
        admission.release(granted)
    finally:
        if not queued.done():
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
        admission.release(first)
        admission.release(second)


@pytest.mark.asyncio
async def test_composed_package_share_reserves_grader_capacity_within_node_budget(monkeypatch, tmp_path):
    config = composed_config({"local": {"package_machine_share": 0.5}})
    monkeypatch.setattr("marinskyrl.task_machine_factories._node_memory_mb", lambda: 704 * 1024)
    pools = {}

    def factory(**settings):
        image, package = local_admission_pools(
            settings["max_concurrent_machines"], settings["package_machine_slots"], tmp_path
        )
        pools["image"] = image
        return package

    monkeypatch.setattr("marinskyrl.task_machine_factories.LocalMachineFactory", factory)
    package = task_machine_factories(config.environment.task_sessions)[Backend.LOCAL]
    images = [await pools["image"].acquire() for _ in range(22)]
    packages = [await asyncio.wait_for(package.acquire(), timeout=1) for _ in range(22)]
    queued = asyncio.create_task(package.acquire())
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(queued), timeout=0.05)
        assert len(images) + len(packages) == 44
    finally:
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        for handle in images:
            pools["image"].release(handle)
        for handle in packages:
            package.release(handle)


def test_explicit_empty_local_settings_reach_the_host_capability_check(monkeypatch):
    config = composed_config({"local": {}})
    assert OmegaConf.to_container(config.environment.task_sessions.local) == {}
    # A host without the supported local sandbox must reject admission. A dropped
    # empty mapping previously silently omitted this backend instead.
    monkeypatch.setattr("shellbox.backends.local.machine.sys.platform", "darwin")
    with pytest.raises(SandboxUnavailable):
        task_machine_factories(config.environment.task_sessions)


def test_local_settings_without_a_pull_token_stay_anonymous(monkeypatch):
    config = composed_config({"local": {}})

    built = {}

    def factory(**kwargs):
        built.update(kwargs)
        return object()

    monkeypatch.setattr("marinskyrl.task_machine_factories.LocalMachineFactory", factory)
    task_machine_factories(config.environment.task_sessions)
    assert built["authfile"] is None
    # The production wiring: a temp-filesystem cache (same device as clone
    # bundles). Bare local runs carry no registry images, so they never clone
    # a rootfs and stay constructible on any host.
    assert built["image_cache"] == Path(tempfile.gettempdir()) / ".cache/shellbox/images"
    assert built["reflink_required"] is False


def test_local_settings_with_registry_images_require_reflink_clones(monkeypatch):
    config = composed_config({"local": {"registry_images": ["ghcr.io/marin-community/rl-data-nemo-skills-sandbox:latest"]}})

    built = {}

    def factory(**kwargs):
        built.update(kwargs)
        return object()

    monkeypatch.setattr("marinskyrl.task_machine_factories.LocalMachineFactory", factory)
    task_machine_factories(config.environment.task_sessions)
    # Prepared-image runs fail closed at construction when clones can neither
    # overlay nor reflink (#12489): a full multi-GiB copy per start is the
    # failure the repro caught.
    assert built["reflink_required"] is True


def test_local_settings_write_a_private_registry_authfile(monkeypatch):
    """A pinned private-image task needs its pull credential as a skopeo authfile."""
    config = composed_config({"local": {"registry_pull_token_env": "GH_TEST_PULL"}})
    monkeypatch.setenv("GH_TEST_PULL", "ghp_testtoken")
    built = {}

    def factory(**kwargs):
        built.update(kwargs)
        return object()

    monkeypatch.setattr("marinskyrl.task_machine_factories.LocalMachineFactory", factory)
    task_machine_factories(config.environment.task_sessions)
    authfile = built["authfile"]
    credentials = json.loads(authfile.read_text())
    pair = base64.b64decode(credentials["auths"]["ghcr.io"]["auth"]).decode()
    assert pair == "pull:ghp_testtoken"
    assert credentials["credsStore"] == ""
    assert authfile.stat().st_mode & 0o777 == 0o600


def test_a_missing_pull_token_fails_admission_with_the_variable_named(monkeypatch):
    config = composed_config({"local": {"registry_pull_token_env": "GH_MISSING_PULL"}})
    monkeypatch.delenv("GH_MISSING_PULL", raising=False)
    with pytest.raises(ValueError, match="GH_MISSING_PULL"):
        task_machine_factories(config.environment.task_sessions)


@pytest.mark.parametrize("settings", [{}, {"local": None}])
def test_omitted_or_null_local_settings_keep_the_backend_disabled(monkeypatch, settings):
    config = composed_config(settings)
    monkeypatch.setattr("marinskyrl.task_machine_factories.shutil.which", lambda name: None)
    factories = task_machine_factories(config.environment.task_sessions)
    assert Backend.LOCAL not in factories
    assert "shellsim" in factories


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
