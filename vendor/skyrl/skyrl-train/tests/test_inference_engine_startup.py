"""Rendezvous port selection and staged-model inference gang recovery."""

import json
from pathlib import Path

import boto3
import ray
from hydra import compose, initialize_config_dir
from rigging.secrets import render_aws_credential_process_ini

from skyrl_train.entrypoints.main_base import create_ray_wrapped_inference_engines_from_config
from skyrl_train.inference_engines import ray_wrapped_inference_engine


def test_staged_dp_engine_restarts_after_actor_death(monkeypatch):
    directory = Path(__file__).parents[1] / "skyrl_train" / "config"
    with initialize_config_dir(config_dir=str(directory.resolve()), version_base=None):
        config = compose(config_name="ppo_base_config")
    config.generator.model_loading = "stage_local"
    config.generator.inference_engine_data_parallel_size = 8
    config.trainer.model_load_retry.backoff_base_seconds = 0.001
    config.trainer.model_load_retry.backoff_cap_seconds = 0.001
    engines = [object()]
    first_attempt = True

    def allocate_gpu_gang(**kwargs):
        nonlocal first_attempt
        if first_attempt:
            first_attempt = False
            raise ray.exceptions.ActorDiedError()
        return engines

    monkeypatch.setattr(ray_wrapped_inference_engine, "create_ray_wrapped_inference_engines", allocate_gpu_gang)
    assert create_ray_wrapped_inference_engines_from_config(config, None) is engines


def test_streamed_engine_resolves_mounted_credential_process_without_exporting_keys(tmp_path, monkeypatch):
    payload = tmp_path / "lease.json"
    payload.write_text(
        json.dumps(
            {
                "Version": 1,
                "AccessKeyId": "fixture-access",
                "SecretAccessKey": "fixture-secret",
                "SessionToken": "fixture-session",
            }
        )
    )
    profile = tmp_path / "credentials"
    profile.write_text(render_aws_credential_process_ini(payload))
    config = tmp_path / "config"
    config.write_text("[default]\ns3 =\n    addressing_style = virtual\n")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(profile))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_PROFILE", "default")
    runtime = ray_wrapped_inference_engine._build_inference_engine_runtime_env(runai_streamer_enabled=True)
    assert runtime["env_vars"]["RUNAI_STREAMER_NO_BOTO3_SESSION"] == "0"
    for name, value in runtime["env_vars"].items():
        monkeypatch.setenv(name, value)
    credentials = boto3.Session().get_credentials()
    assert credentials.method == "custom-process"
    frozen = credentials.get_frozen_credentials()
    assert (frozen.access_key, frozen.secret_key, frozen.token) == (
        "fixture-access",
        "fixture-secret",
        "fixture-session",
    )
    assert not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"} & runtime["env_vars"].keys()
