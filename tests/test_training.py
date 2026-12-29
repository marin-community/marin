# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fray.types import ResourceConfig
from fsspec.implementations.memory import MemoryFileSystem
from levanter.adaptor import LoraAdaptorConfig
from levanter.checkpoint import CheckpointerConfig, discover_checkpoint_candidates
from levanter.data.text.datasets import DatasetComponent
from levanter.data.text.preference import PreferenceChatLmDatasetFormat, PreferenceLmDataConfig
from levanter.infra.cli_helpers import CliConfig
from levanter.main import train_lm
from levanter.main.train_dpo import TrainDpoConfig
from levanter.trainer import TrainerConfig
from marin.processing.tokenize import tokenized_cache_stats_path
from marin.training.levanter import (
    GPU_NCCL_TERMINATION_TIMEOUT_FLAG,
    _maybe_auto_resolve_dpo_schedule,
    _resolve_run_id,
    apply_output_path,
    doublecheck_paths,
    resolve_training_env,
)
from marin.training.training import (
    TrainDpoOnPodConfig,
    TrainLmOnPodConfig,
    temporary_checkpoint_base_path,
)
from rigging.filesystem.storage_path import prefix_join


@pytest.fixture
def trainer_config():
    """Create a basic trainer config for tests."""
    return TrainerConfig(
        id="test-run",
        checkpointer=CheckpointerConfig(),
    )


@dataclasses.dataclass
class MockDataConfig:
    """Mock data config for testing."""

    cache_dir: str
    auto_build_caches: bool = False


@dataclasses.dataclass
class MockNestedDataConfig:
    """Mock nested data config for testing."""

    cache_dir: str
    subdir: dict


@dataclasses.dataclass
class MockNestedConfig:
    """Mock nested config for testing."""

    path: str


def test_lm_config_with_train_urls_allowed_out_of_region(trainer_config):
    """train/validation source URLs are exempt from region checks."""
    with (
        patch("rigging.filesystem.cluster_config.marin_region", return_value="us-central1"),
        patch("rigging.filesystem.cluster_config.get_bucket_location", return_value="us-east1"),
    ):
        config = TrainLmOnPodConfig(
            train_config=train_lm.TrainLmConfig(
                data={"train_urls": ["gs://bucket/path"]},  # type: ignore[arg-type]
                trainer=trainer_config,
            ),
            resources=ResourceConfig.with_tpu("v4-8"),
        )
        doublecheck_paths(config)


def test_temporary_checkpoint_base_path_uses_cluster_local_scratch():
    with patch.dict(
        os.environ,
        {
            "MARIN_PREFIX": "s3://marin-us-east-02a/marin",
            "MARIN_TEMP_PREFIX": "s3://hero-checkpoints",
        },
    ):
        assert temporary_checkpoint_base_path("s3://marin-us-east-02a/experiments/grug/base-trial") == (
            "s3://hero-checkpoints/tmp/ttl=14d/checkpoints-temp/"
            "marin-us-east-02a/experiments/grug/base-trial/checkpoints"
        )


def test_apply_output_path_sets_run_specific_temp_checkpoints(trainer_config):
    with (
        patch("rigging.filesystem.cluster_config.urllib.request.urlopen", side_effect=OSError("not on GCP")),
        patch.dict(os.environ, {"MARIN_PREFIX": "gs://marin-us-central1/scratch"}),
    ):
        updated = apply_output_path(
            train_lm.TrainLmConfig(trainer=trainer_config),
            "gs://marin-us-east5/experiments/grug/base-trial",
        )

    checkpointer = updated.trainer.checkpointer
    assert checkpointer.base_path == "gs://marin-us-east5/experiments/grug/base-trial/checkpoints"
    assert checkpointer.temporary_base_path == (
        "gs://marin-us-east5/tmp/ttl=14d/checkpoints-temp/marin-us-east5/experiments/grug/base-trial/checkpoints"
    )
    assert checkpointer.append_run_id_to_base_path is False
    assert updated.hf_save_path == "gs://marin-us-east5/experiments/grug/base-trial/hf"
    assert updated.hf_generation_config_defaults == {
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
    }


def test_apply_output_path_preserves_explicit_generation_config_defaults(trainer_config):
    explicit = {"do_sample": True, "temperature": 0.2}
    with patch(
        "marin.training.training.marin_temp_bucket",
        return_value="gs://tmp/ttl=14d/checkpoints-temp/example-run",
    ):
        updated = apply_output_path(
            train_lm.TrainLmConfig(
                trainer=trainer_config,
                hf_generation_config_defaults=explicit,
            ),
            "gs://bucket/checkpoints/lm/example-run",
        )

    assert updated.hf_generation_config_defaults == explicit


@pytest.mark.parametrize(
    ("previous_bucket", "temp_override", "write_bucket"),
    [
        ("marin-us-east-02a", None, "marin-us-east-08a"),
        ("hero-checkpoints", None, "marin-us-east-08a"),
        ("marin-us-east-08a", "s3://hero-checkpoints", "hero-checkpoints"),
    ],
)
def test_coreweave_resume_across_scratch_cutover_finds_latest_checkpoint(
    trainer_config, previous_bucket, temp_override, write_bucket, monkeypatch, tmp_path
):
    monkeypatch.delenv("MARIN_TEMP_PREFIX", raising=False)
    if temp_override is not None:
        monkeypatch.setenv("MARIN_TEMP_PREFIX", temp_override)
    output_path = f"s3://marin-us-east-02a/marin/{tmp_path.name}"
    updated = apply_output_path(train_lm.TrainLmConfig(trainer=trainer_config), output_path)
    trainer = updated.trainer
    permanent = f"{output_path}/checkpoints"
    key = f"marin-us-east-02a/marin/{tmp_path.name}/checkpoints"
    destination = f"s3://{write_bucket}/tmp/ttl=14d/checkpoints-temp/{key}"
    previous = f"s3://{previous_bucket}/tmp/ttl=14d/checkpoints-temp/{key}"
    filesystem = MemoryFileSystem()
    for root, step in [(permanent, 10), (destination, 20), (previous, 30)]:
        checkpoint = prefix_join(root, f"step-{step}")
        filesystem.makedirs(checkpoint, exist_ok=True)
        filesystem.pipe(
            prefix_join(checkpoint, "metadata.json"),
            json.dumps({"step": step, "timestamp": "2026-10-19T00:00:00"}).encode(),
        )

    paths = trainer.checkpoint_search_paths("test-run")
    assert discover_checkpoint_candidates(*paths, fs=filesystem)[-1].path == f"{previous}/step-30"
    assert trainer.checkpointer.temporary_base_path == destination


def test_apply_output_path_preserves_explicit_restore_roots(trainer_config, monkeypatch):
    monkeypatch.delenv("MARIN_TEMP_PREFIX", raising=False)
    trainer = dataclasses.replace(trainer_config, load_checkpoint_path=["s3://marin-us-east-02a/recovery"])
    updated = apply_output_path(train_lm.TrainLmConfig(trainer=trainer), "s3://marin-us-east-02a/marin/run")
    assert updated.trainer.checkpoint_search_paths("test-run") == ["s3://marin-us-east-02a/recovery"]


def test_apply_output_path_does_not_enable_adapter_hf_export_without_steps(trainer_config):
    with patch(
        "marin.training.training.marin_temp_bucket",
        return_value="gs://tmp/ttl=14d/checkpoints-temp/example-run",
    ):
        updated = apply_output_path(
            TrainDpoConfig(
                trainer=dataclasses.replace(trainer_config, num_train_steps=1),
                adapter=LoraAdaptorConfig(),
                hf_save_steps=None,
            ),
            "gs://bucket/checkpoints/dpo/example-run",
        )

    assert updated.hf_save_path is None
    assert updated.merged_hf_save_path is None


def test_apply_output_path_routes_adapter_hf_export_to_peft(trainer_config):
    with patch(
        "marin.training.training.marin_temp_bucket",
        return_value="gs://tmp/ttl=14d/checkpoints-temp/example-run",
    ):
        updated = apply_output_path(
            TrainDpoConfig(
                trainer=dataclasses.replace(trainer_config, num_train_steps=1),
                adapter=LoraAdaptorConfig(),
                hf_save_steps=10,
            ),
            "gs://bucket/checkpoints/dpo/example-run",
        )

    assert updated.hf_save_path is None
    assert updated.peft_save_path == "gs://bucket/checkpoints/dpo/example-run/hf"
    assert updated.merged_hf_save_path is None


def test_recursive_path_checking(trainer_config):
    """Paths are checked recursively in nested structures."""
    with (
        patch("rigging.filesystem.cluster_config.marin_region", return_value="us-central1"),
        patch("rigging.filesystem.cluster_config.get_bucket_location", return_value="us-east1"),
    ):
        nested_data = MockNestedDataConfig(
            cache_dir="gs://bucket/path", subdir={"file": "gs://bucket/other/path", "list": ["gs://bucket/another/path"]}
        )
        config = TrainLmOnPodConfig(
            train_config=train_lm.TrainLmConfig(
                data=nested_data,
                trainer=trainer_config,
            ),
            resources=ResourceConfig.with_tpu("v4-8"),
        )
        with pytest.raises(ValueError, match="not in the same region"):
            doublecheck_paths(config)


def test_dataclass_recursive_checking(trainer_config):
    """Paths are checked recursively in dataclass objects."""
    with (
        patch("rigging.filesystem.cluster_config.marin_region", return_value="us-central1"),
        patch("rigging.filesystem.cluster_config.get_bucket_location", return_value="us-east1"),
    ):
        config = TrainLmOnPodConfig(
            train_config=train_lm.TrainLmConfig(
                data=MockDataConfig(cache_dir=MockNestedConfig(path="gs://bucket/path")),  # type: ignore
                trainer=trainer_config,
            ),
            resources=ResourceConfig.with_tpu("v4-8"),
        )
        with pytest.raises(ValueError, match="not in the same region"):
            doublecheck_paths(config)


def test_pathlib_path_handling(trainer_config):
    """pathlib.Path objects that represent GCS URIs are handled correctly."""
    with (
        patch("rigging.filesystem.cluster_config.marin_region", return_value="us-central1"),
        patch("rigging.filesystem.cluster_config.get_bucket_location", return_value="us-east1"),
    ):
        config = TrainLmOnPodConfig(
            train_config=train_lm.TrainLmConfig(
                data=MockDataConfig(cache_dir=Path("gs://bucket/path")),
                trainer=trainer_config,
            ),
            resources=ResourceConfig.with_tpu("v4-8"),
        )
        with pytest.raises(ValueError, match="not in the same region"):
            doublecheck_paths(config)


def test_tokenized_cache_stats_path_handles_local_and_gcs_paths():
    assert tokenized_cache_stats_path("/tmp/cache", "train") == "/tmp/cache/train/.stats.json"
    assert (
        tokenized_cache_stats_path("gs://bucket/cache_root", "validation")
        == "gs://bucket/cache_root/validation/.stats.json"
    )


def test_resolve_run_id_imputes_basename_of_output_path(trainer_config):
    config = train_lm.TrainLmConfig(trainer=dataclasses.replace(trainer_config, id=None))
    updated, run_id = _resolve_run_id(config, output_path="gs://bucket/checkpoints/dpo/example-run", env_run_id=None)
    assert run_id == "example-run"
    assert updated.trainer.id == "example-run"


def test_resolve_run_id_prefers_explicit_id_over_output_path(trainer_config):
    config = train_lm.TrainLmConfig(trainer=dataclasses.replace(trainer_config, id="explicit-run"))
    updated, run_id = _resolve_run_id(
        config, output_path="gs://bucket/checkpoints/dpo/example-run", env_run_id="from-env"
    )
    assert run_id == "explicit-run"
    assert updated.trainer.id == "explicit-run"


def test_auto_resolve_dpo_schedule_from_stats(trainer_config, tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir(parents=True)
    (train_dir / ".stats.json").write_text(json.dumps({"total_tokens": 0, "total_elements": 108765}))

    data = PreferenceLmDataConfig(
        components={
            "prefs": DatasetComponent(
                cache_dir=str(tmp_path),
                format=PreferenceChatLmDatasetFormat(),
            )
        },
        train_weights={"prefs": 1.0},
    )
    train_config = TrainDpoConfig(
        data=data,
        trainer=dataclasses.replace(trainer_config, train_batch_size=64, num_train_steps=1, steps_per_eval=1),
        validation_split_fraction=None,
    )
    config = TrainDpoOnPodConfig(
        train_config=train_config,
        resources=ResourceConfig.with_tpu("v4-8"),
        auto_num_epochs=1.0,
        auto_validation_runs=5,
    )

    resolved = _maybe_auto_resolve_dpo_schedule(config)

    assert resolved.train_config.trainer.num_train_steps == 1700
    assert resolved.train_config.run_initial_eval is True
    assert resolved.train_config.scheduled_eval_steps == [425, 850, 1275]


def test_auto_resolve_dpo_schedule_applies_validation_split(trainer_config, tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir(parents=True)
    (train_dir / ".stats.json").write_text(json.dumps({"total_tokens": 0, "total_elements": 250}))

    data = PreferenceLmDataConfig(
        components={
            "prefs": DatasetComponent(
                cache_dir=str(tmp_path),
                format=PreferenceChatLmDatasetFormat(),
            )
        },
        train_weights={"prefs": 1.0},
    )
    train_config = TrainDpoConfig(
        data=data,
        trainer=dataclasses.replace(trainer_config, train_batch_size=128, num_train_steps=1, steps_per_eval=1),
        validation_split_fraction=0.1,
    )
    config = TrainDpoOnPodConfig(
        train_config=train_config,
        resources=ResourceConfig.with_tpu("v4-8"),
        auto_num_epochs=1.0,
    )

    resolved = _maybe_auto_resolve_dpo_schedule(config)

    assert resolved.train_config.trainer.num_train_steps == 2


def test_auto_resolve_dpo_schedule_does_not_require_stats_for_eval_only(trainer_config, tmp_path):
    data = PreferenceLmDataConfig(
        components={
            "prefs": DatasetComponent(
                cache_dir=str(tmp_path),
                format=PreferenceChatLmDatasetFormat(),
            )
        },
        train_weights={"prefs": 1.0},
    )
    train_config = TrainDpoConfig(
        data=data,
        trainer=dataclasses.replace(trainer_config, train_batch_size=64, num_train_steps=100, steps_per_eval=1),
        validation_split_fraction=None,
    )
    config = TrainDpoOnPodConfig(
        train_config=train_config,
        resources=ResourceConfig.with_tpu("v4-8"),
        auto_validation_runs=5,
    )

    resolved = _maybe_auto_resolve_dpo_schedule(config)

    assert resolved.train_config.trainer.num_train_steps == 100
    assert resolved.train_config.run_initial_eval is True
    assert resolved.train_config.scheduled_eval_steps == [25, 50, 75]


def test_resolve_training_env_adds_collective_watchdog_for_gpu():
    """A GPU run appends the collective-watchdog flag without dropping operator XLA_FLAGS; CPU is untouched."""
    base = {
        "JAX_COMPILATION_CACHE_DIR": "/tmp/cache",  # preset skips the temp-bucket lookup
        "XLA_FLAGS": "--xla_gpu_enable_latency_hiding_scheduler=true",
    }
    with patch("marin.training.levanter._cli_helpers_module") as mod:
        mod.return_value.load_config.return_value = CliConfig()
        gpu_flags = resolve_training_env(dict(base), ResourceConfig.with_gpu("H100", count=8))["XLA_FLAGS"]
        cpu_flags = resolve_training_env(dict(base), ResourceConfig.with_cpu())["XLA_FLAGS"]

    assert "--xla_gpu_enable_latency_hiding_scheduler=true" in gpu_flags
    assert GPU_NCCL_TERMINATION_TIMEOUT_FLAG in gpu_flags
    assert cpu_flags == base["XLA_FLAGS"]


@pytest.mark.parametrize(
    "overrides, expected_time, expected_limit",
    [
        ({}, "60", "125000"),
        (
            {
                "TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS": "300",
                "TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES": "1",
            },
            "300",
            "1",
        ),
    ],
)
def test_resolve_training_env_bounds_stalled_tensorstore_requests(overrides, expected_time, expected_limit):
    base = {"JAX_COMPILATION_CACHE_DIR": "/tmp/cache", **overrides}
    with patch("marin.training.levanter._cli_helpers_module") as mod:
        mod.return_value.load_config.return_value = CliConfig()
        env = resolve_training_env(base, ResourceConfig.with_gpu("H100", count=8))

    assert env["TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS"] == expected_time
    assert env["TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES"] == expected_limit
