"""Credential selection for task backends and remote graders."""

import cloud.iris.iris_backend as launcher
import pytest
from omegaconf import OmegaConf


def test_unlisted_daytona_needs_no_credentials(monkeypatch):
    monkeypatch.delenv("UNUSED_DAYTONA_KEY", raising=False)
    sessions = OmegaConf.create(
        {"factory_order": ["shellsim"], "daytona": {"api_key_env": "UNUSED_DAYTONA_KEY", "ttl_minutes": 60}}
    )
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {"environment": {"task_sessions": sessions}},
        }
    )

    assert launcher.config_task_settings(config) == launcher.TaskSettings(environment={})


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("backend", ["remote_judge", "daytona"])
def test_backend_secret_is_resolved_for_training_without_mutating_launch_config(monkeypatch, export, backend):
    config = OmegaConf.create(
        {
            "runtime": {
                "entrypoint": launcher.CHECKPOINT_EXPORT_ENTRYPOINT if export else "train",
                "task_env": {"SETTING": 1},
            },
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "factory_order": ["daytona"] if backend == "daytona" else ["shellsim"],
                        backend: {"api_key_env": "JUDGE_TEST_KEY"},
                    }
                }
            },
        }
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("JUDGE_TEST_KEY", "secret-at-submission")
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-forward")
    expected = {"SETTING": "1"}
    expected = launcher.TaskSettings(
        environment=expected, secrets={} if export else {"JUDGE_TEST_KEY": "secret-at-submission"}
    )
    assert launcher.config_task_settings(config) == expected
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("JUDGE_TEST_KEY")
    if export:
        assert launcher.config_task_settings(config) == expected
    else:
        with pytest.raises(ValueError, match="JUDGE_TEST_KEY"):
            launcher.config_task_settings(config)


def test_task_rollouts_forward_separate_training_and_evaluation_credentials(monkeypatch):
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "factory_order": ["daytona"],
                        "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
                        "evaluation_backend_options": {"daytona": {"api_key_env": "EVAL_ORG_KEY"}},
                    }
                },
            },
        }
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("DAYTONA_RL_API_KEY", "rl-credential")
    monkeypatch.setenv("EVAL_ORG_KEY", "eval-credential")
    monkeypatch.setenv("DAYTONA_API_KEY", "generic-credential")
    assert launcher.config_task_settings(config) == launcher.TaskSettings(
        environment={},
        secrets={
            "DAYTONA_RL_API_KEY": "rl-credential",
            "EVAL_ORG_KEY": "eval-credential",
        },
    )
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("EVAL_ORG_KEY")
    with pytest.raises(ValueError, match="EVAL_ORG_KEY"):
        launcher.config_task_settings(config)


@pytest.mark.parametrize("key_env", ["", "JUDGE_LOOP_KEY"])
def test_loop_judge_endpoint_credential_selection(monkeypatch, key_env):
    """The remote judge session names its credential by env var."""
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "remote_judge": (
                            {"base_url": "https://judge.invalid/v1", "api_key_env": key_env} if key_env else None
                        )
                    }
                },
                "generator": {"loop_judge": {"enabled": bool(key_env)}},
            },
        },
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("JUDGE_LOOP_KEY", "judge-credential")
    expected = launcher.TaskSettings(environment={}, secrets={"JUDGE_LOOP_KEY": "judge-credential"} if key_env else {})
    assert launcher.config_task_settings(config) == expected
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("JUDGE_LOOP_KEY")
    if key_env:
        with pytest.raises(ValueError, match="JUDGE_LOOP_KEY"):
            launcher.config_task_settings(config)
    else:
        assert launcher.config_task_settings(config) == launcher.TaskSettings(environment={})
