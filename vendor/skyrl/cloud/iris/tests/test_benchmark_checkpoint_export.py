from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.numpy import save_file

from cloud.iris.benchmark_checkpoint_export import load_benchmark_training, verify_export
from cloud.iris.tests.launch_config_fixtures import raw_launch_config
from marinskyrl.model_manifest import write_local_model_manifest
from skyrl_train.hf_model_io import finish_hf_export_fragments, save_hf_export_fragment


def test_benchmark_reads_the_saved_training_receipt(tmp_path):
    launch = raw_launch_config()
    path = tmp_path / "resolved.yaml"
    OmegaConf.save({"config": launch}, path)

    config = load_benchmark_training(str(path))

    assert config.iris.allocation.gpu_variant == "H100"
    assert config.artifacts.checkpoint_root == "s3://runs/smoke/checkpoints"


def _write_export(path: Path, *, separate_shards: bool, first_value: int, generation_config: str) -> None:
    path.mkdir()
    weights = {"first": np.array([first_value, 2], dtype=np.int32), "second": np.array([3, 4], dtype=np.int32)}
    if separate_shards:
        for name, tensor in weights.items():
            save_file({name: tensor}, path / f"{name}.safetensors")
    else:
        save_file(weights, path / "model.safetensors")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (path / filename).write_text("{}")
    (path / "generation_config.json").write_text(generation_config)
    write_local_model_manifest(path)


@pytest.mark.parametrize(
    ("first_value", "generation_config", "error"),
    [(1, "{}", None), (0, "{}", "Tensor differs from baseline: first"), (1, "{}\n", "generation_config.json")],
)
def test_export_gate_checks_values_and_config_bytes_across_shard_layouts(
    tmp_path, first_value, generation_config, error
):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    _write_export(baseline, separate_shards=False, first_value=1, generation_config="{}")
    _write_export(candidate, separate_shards=True, first_value=first_value, generation_config=generation_config)

    if error is None:
        assert verify_export(str(baseline), str(candidate)) == 2
    else:
        with pytest.raises(ValueError, match=error):
            verify_export(str(baseline), str(candidate))


@pytest.mark.parametrize(("writers", "stream"), [(2, False), (1, True), (2, True)])
def test_experimental_writers_preserve_tensors_and_config(tmp_path, monkeypatch, writers, stream):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    _write_export(baseline, separate_shards=False, first_value=1, generation_config="{}")
    candidate.mkdir()
    weights = [
        (name, torch.tensor(values, dtype=torch.int32))
        for name, values in (
            ("first", [1, 2]),
            ("second", [3, 4]),
        )
    ]

    def save_configs(root):
        for path in baseline.glob("*.json"):
            if path.name in {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}:
                copyfile(path, Path(root) / path.name)

    local_shards = []

    def upload_file(source, destination, *, max_concurrency=None):
        if Path(source).suffix == ".safetensors":
            local_shards.append(source)
        copyfile(source, destination)

    monkeypatch.setattr("skyrl_train.hf_model_io.io.upload_file", upload_file)
    fragments = [
        save_hf_export_fragment(
            weights,
            str(candidate),
            rank=rank,
            writer_count=writers,
            stream_weights=stream,
            save_configs=save_configs,
            upload_max_concurrency=None,
        )
        for rank in range(writers)
    ]
    finish_hf_export_fragments(fragments, str(candidate))

    assert verify_export(str(baseline), str(candidate)) == 2
    assert len(local_shards) == (0 if stream else writers)
