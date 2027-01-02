"""Rendezvous port selection and staged-model inference gang recovery."""

from pathlib import Path

import ray
from hydra import compose, initialize_config_dir
from marinskyrl.runtime_options import H3_ORTH_METADATA_PATH, H3_ORTH_VLLM_WORKER
from omegaconf import open_dict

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


def test_streamed_h3_orth_worker_gets_staged_policy_metadata(monkeypatch, tmp_path):
    config_dir = Path(__file__).parents[1] / "skyrl_train" / "config"
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        config = compose(config_name="ppo_base_config")
    with open_dict(config.trainer.policy.model):
        config.trainer.policy.model.source_uri = "s3://region/arm-h3-orth"
        config.trainer.policy.model.path = str(tmp_path)
    config.generator.model_loading = "stream"
    with open_dict(config.generator.engine_init_kwargs):
        config.generator.engine_init_kwargs.worker_cls = H3_ORTH_VLLM_WORKER
        config.generator.engine_init_kwargs.additional_config = {"min_repeat_tokens": 3}

    def start_engines(*, pretrain, engine_init_kwargs, **_):
        assert pretrain.startswith("s3://")
        assert engine_init_kwargs["load_format"] == "runai_streamer"
        assert engine_init_kwargs["additional_config"] == {
            "min_repeat_tokens": 3,
            H3_ORTH_METADATA_PATH: str(tmp_path),
        }
        return []

    monkeypatch.setattr(ray_wrapped_inference_engine, "create_ray_wrapped_inference_engines", start_engines)
    assert create_ray_wrapped_inference_engines_from_config(config, None) == []
