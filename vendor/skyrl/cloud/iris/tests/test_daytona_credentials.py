"""Iris task settings for sandbox backends and remote graders."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf
from rigging.redaction import is_credential_env_var
from rigging.secrets import SecretBehavior
from shellbox.deployment import DAYTONA_EGRESS

import cloud.iris.iris_backend as launcher
from cloud.iris.tests.launch_config_fixtures import raw_launch_config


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


def _mount_secrets(tmp_path, monkeypatch, values, *, openbao=()):
    """Write a fake rigging secrets bundle and point RIGGING_SECRETS_DIR at it."""
    for name, value in values.items():
        (tmp_path / name).write_text(value)
    if openbao:
        (tmp_path / ".openbao-secret-names").write_text("\n".join(openbao) + "\n")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))


def _child_job(monkeypatch):
    for name in launcher.OPTIONAL_PROVIDER_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(launcher, "get_job_info", lambda: SimpleNamespace(task_id="in-job"))


def _daytona_config():
    return OmegaConf.create(
        {
            "runtime": {"entrypoint": "train", "task_env": {}},
            "skyrl": {
                "environment": {
                    "task_sessions": {
                        "factory_order": ["daytona"],
                        "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
                    }
                }
            },
        }
    )


def test_child_task_settings_inherit_openbao_fetched_credential(tmp_path, monkeypatch):
    monkeypatch.delenv("DAYTONA_RL_API_KEY", raising=False)
    _mount_secrets(tmp_path, monkeypatch, {"DAYTONA_RL_API_KEY": "rl-credential"}, openbao=("DAYTONA_RL_API_KEY",))
    _child_job(monkeypatch)

    settings = launcher.config_task_settings(_daytona_config())

    assert settings.secrets == {}
    assert settings.inherited_secret_names == ("DAYTONA_RL_API_KEY",)


def test_child_task_settings_refuse_locally_mounted_credential(tmp_path, monkeypatch):
    monkeypatch.delenv("DAYTONA_RL_API_KEY", raising=False)
    _mount_secrets(tmp_path, monkeypatch, {"DAYTONA_RL_API_KEY": "rl-credential"})
    _child_job(monkeypatch)

    with pytest.raises(ValueError, match="DAYTONA_RL_API_KEY.*--secret-ref"):
        launcher.config_task_settings(_daytona_config())


def test_child_launch_submits_no_secret_values(tmp_path, monkeypatch):
    raw = raw_launch_config()
    raw["run"]["submission"] = "detach"
    raw["skyrl"]["environment"] = {
        "task_sessions": {
            "factory_order": ["daytona"],
            "daytona": {"api_key_env": "DAYTONA_RL_API_KEY"},
            "remote_judge": {"base_url": "https://api.together.ai/v1", "api_key_env": "JUDGE_TEST_KEY"},
        }
    }
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    monkeypatch.delenv("DAYTONA_RL_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_TEST_KEY", raising=False)
    monkeypatch.delenv("MARIN_TEMP_PREFIX", raising=False)
    _mount_secrets(
        tmp_path,
        monkeypatch,
        {"DAYTONA_RL_API_KEY": "rl-credential", "JUDGE_TEST_KEY": "judge-credential", "MARIN_TEMP_PREFIX": "temp"},
        openbao=("DAYTONA_RL_API_KEY", "JUDGE_TEST_KEY", "MARIN_TEMP_PREFIX"),
    )
    _child_job(monkeypatch)
    submitted = {}

    def submit(**kwargs):
        submitted.update(kwargs)
        return SimpleNamespace(job_id="/user/smoke")

    @contextmanager
    def submission_client(*_args):
        yield SimpleNamespace(submit=submit), None

    monkeypatch.setattr(launcher, "submission_client", submission_client)
    monkeypatch.setattr(launcher, "find_project_root", lambda _path: tmp_path)
    backend = launcher.IrisBackend(forward_env=("MARIN_TEMP_PREFIX",))
    assert backend.launch(config_path).job_state == "submitted"

    environment = submitted["environment"]
    assert environment.secrets == {}
    assert environment.secret_refs == ()
    assert environment.secret_behavior == SecretBehavior.INHERIT
    assert not {name for name in environment.env_vars or () if is_credential_env_var(name, environment.env_vars[name])}
    assert "MARIN_TEMP_PREFIX" not in (environment.env_vars or {})


def test_child_environment_forwards_plain_env_and_inherits_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("DAYTONA_RL_API_KEY", raising=False)
    _mount_secrets(tmp_path, monkeypatch, {"DAYTONA_RL_API_KEY": "rl-credential"}, openbao=("DAYTONA_RL_API_KEY",))
    _child_job(monkeypatch)
    monkeypatch.setenv("MARIN_TEMP_PREFIX", "gs://marin-temp")
    settings = launcher.config_task_settings(_daytona_config())
    args = SimpleNamespace(
        launch_config_bundle=launcher.BundledLaunchConfig(task_path="/tmp/smoke.yaml", payload="cGF5bG9hZA=="),
        cluster="cw-us-east-02a",
        job_name="smoke",
        rendezvous_dir=None,
        wandb_entity=None,
    )

    environment = launcher.task_environment(args, settings, forward_env=("MARIN_TEMP_PREFIX",))

    assert environment.secrets == {}
    assert environment.env_vars["MARIN_TEMP_PREFIX"] == "gs://marin-temp"


def test_child_launch_refuses_unmanaged_forwarded_credential(tmp_path, monkeypatch):
    monkeypatch.delenv("EXTRA_API_KEY", raising=False)
    _mount_secrets(tmp_path, monkeypatch, {"EXTRA_API_KEY": "extra-credential"})
    _child_job(monkeypatch)

    with pytest.raises(ValueError, match="EXTRA_API_KEY.*--secret-ref"):
        launcher.IrisBackend(forward_env=("EXTRA_API_KEY",))

