"""Iris task settings for sandbox backends and remote graders."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf
from marinskyrl.runtime_options import shellbox_configs
from shellbox.deployment import DAYTONA_EGRESS

import cloud.iris.iris_backend as launcher
from cloud.iris.tests.launch_config_fixtures import raw_launch_config


def test_shellbox_configs_derive_the_daytona_lifecycle_from_the_session_clock():
    sessions = {
        "factory_order": ["daytona"],
        "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
        "session": {"attempt_timeout": 7200},
    }

    training, _ = shellbox_configs(sessions)

    lifecycle = training.options["daytona"]["lifecycle"]
    assert lifecycle.ttl_minutes * 60 > 7200
    assert lifecycle.auto_stop_interval * 60 > 7200
    assert lifecycle.auto_delete_interval > 0


def test_shellbox_configs_size_the_lifecycle_from_per_dataset_limits():
    sessions = {
        "factory_order": ["daytona"],
        "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
        "session": {"attempt_timeout": 600},
        "task_spec": {"by_dataset": {"long": {"total_turn_timeout": 7200}}},
    }

    training, _ = shellbox_configs(sessions)

    lifecycle = training.options["daytona"]["lifecycle"]
    assert lifecycle.ttl_minutes * 60 > 7200
    assert lifecycle.auto_stop_interval * 60 > 7200


def test_shellbox_configs_refuse_a_lifecycle_shorter_than_the_session_clock():
    sessions = {
        "factory_order": ["daytona"],
        "daytona": {
            "api_key_env": "DAYTONA_RL_API_KEY",
            "lifecycle": {"ttl_minutes": 30, "auto_stop_interval": 30, "auto_delete_interval": 30},
        },
        "session": {"attempt_timeout": 7200},
    }

    with pytest.raises(ValueError, match="lifecycle"):
        shellbox_configs(sessions)


def test_shellbox_configs_require_a_session_clock_for_daytona():
    sessions = {"factory_order": ["daytona"], "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"}}

    with pytest.raises(ValueError, match="session clock or a declared lifecycle"):
        shellbox_configs(sessions)


def test_unlisted_daytona_needs_no_credentials(monkeypatch):
    monkeypatch.delenv("UNUSED_DAYTONA_KEY", raising=False)
    sessions = OmegaConf.create(
        {"factory_order": ["shellsim"], "daytona": {"api_key_env": "UNUSED_DAYTONA_KEY"}}
    )
    config = OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {"environment": {"task_sessions": sessions}},
        }
    )

    settings = launcher.config_task_settings(config)
    assert settings.environment == {}
    assert not settings.egress_allow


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
                        "session": {"attempt_timeout": 1800},
                        backend: {
                            "api_key_env": "JUDGE_TEST_KEY",
                            **({"base_url": "https://judge.example.org/v1"} if backend == "remote_judge" else {}),
                        },
                    }
                }
            },
        }
    )
    serialized = OmegaConf.to_yaml(config)
    monkeypatch.setenv("JUDGE_TEST_KEY", "secret-at-submission")
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-forward")
    settings = launcher.config_task_settings(config)
    assert settings.environment == {"SETTING": "1"}
    assert settings.secrets == ({} if export else {"JUDGE_TEST_KEY": "secret-at-submission"})
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("JUDGE_TEST_KEY")
    if export:
        assert launcher.config_task_settings(config) == settings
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
                        "session": {"attempt_timeout": 1800},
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
    assert launcher.config_task_settings(config).secrets == {
        "DAYTONA_RL_API_KEY": "rl-credential",
        "EVAL_ORG_KEY": "eval-credential",
    }
    assert OmegaConf.to_yaml(config) == serialized
    monkeypatch.delenv("EVAL_ORG_KEY")
    with pytest.raises(ValueError, match="EVAL_ORG_KEY"):
        launcher.config_task_settings(config)


def test_launch_declares_daytona_and_remote_judge_hosts(tmp_path, monkeypatch):
    raw = raw_launch_config()
    raw["run"]["submission"] = "detach"
    raw["skyrl"]["environment"] = {
        "task_sessions": {
            "factory_order": ["daytona"],
            "daytona": {"api_key_env": "TRAIN_TEST_KEY"},
            "evaluation_backend_options": {"daytona": {"api_key_env": "EVAL_TEST_KEY"}},
            "remote_judge": {"base_url": "https://api.together.ai/v1", "api_key_env": "JUDGE_TEST_KEY"},
        }
    }
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("TRAIN_TEST_KEY", "train-test")
    monkeypatch.setenv("EVAL_TEST_KEY", "eval-test")
    monkeypatch.setenv("JUDGE_TEST_KEY", "judge-test")
    submitted = {}

    def submit(**kwargs):
        submitted.update(kwargs)
        return SimpleNamespace(job_id="/user/smoke")

    @contextmanager
    def submission_client(*_args):
        yield SimpleNamespace(submit=submit), None

    monkeypatch.setattr(launcher, "submission_client", submission_client)
    monkeypatch.setattr(launcher, "find_project_root", lambda _path: tmp_path)
    assert launcher.IrisBackend().launch(config_path).job_state == "submitted"
    assert set(submitted["egress_allow"]) == {*DAYTONA_EGRESS, "api.together.ai"}
