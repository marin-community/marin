# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from cloud.iris import task_runtime
from datasets import Dataset
from marinskyrl.resource_locator import RolloutModelLoading
from omegaconf import OmegaConf
from skyrl_train.dataset.dataset import read_prompt_files
from skyrl_train.tokenizer import validate_checkpoint_vocabulary
from skyrl_train.training_batch import TrainingInputBatch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from experiments.post_training.long_loop.sampling_scale_probe import (
    expanded_batch,
    rollout_data_config,
    stage_rollout_model,
)


@pytest.mark.parametrize("scale, samples", [(2, 2048), (4, 8192)])
def test_retained_batch_expansion_keeps_masks_and_original_metadata(scale, samples):
    values = torch.arange(512).reshape(512, 1)
    batch = TrainingInputBatch({"sequences": values, "loss_mask": (values % 3 == 0).float()})
    batch.metadata = {"global_step": 17, "pad_size": 0, "response_length": 1}
    expanded = expanded_batch(batch, scale)
    assert expanded.batch_size == samples
    assert expanded["loss_mask"].sum() == batch["loss_mask"].sum() * (samples // 512)
    torch.testing.assert_close(expanded["sequences"][:512], batch["sequences"])
    assert batch.metadata["global_step"] == 17
    expanded.metadata["response_length"] = 2
    assert batch.metadata["response_length"] == 1


def test_rollout_stages_model_only_export_with_declared_tokenizer(tmp_path, monkeypatch):
    source = tmp_path / "export"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "llama", "vocab_size": 3}))
    (source / "model.safetensors").write_bytes(b"weights stay remote")
    tokenizer_source = tmp_path / "tokenizer"
    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(tokenizer_source)
    monkeypatch.setattr(task_runtime.tempfile, "gettempdir", lambda: str(tmp_path / "node"))
    cfg = OmegaConf.create(
        {
            "trainer": {
                "policy": {
                    "model": {
                        "source_uri": source.as_uri(),
                        "source_identity": "export@v1",
                        "tokenizer_path": str(tokenizer_source),
                        "tokenizer_revision": "a" * 40,
                    }
                }
            },
            "generator": {"model_loading": RolloutModelLoading.STREAM},
        }
    )
    model_path, tokenizer_path = stage_rollout_model(cfg)
    loaded = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    validate_checkpoint_vocabulary(
        loaded,
        checkpoint_path=model_path,
        checkpoint_revision=None,
        checkpoint_identity="export@v1",
        tokenizer_identity="declared@a",
        disable_fast_tokenizer=False,
    )
    assert loaded.encode("hello") == [1]
    assert not (Path(model_path) / "model.safetensors").exists()
    assert not (source / "tokenizer.json").exists()


def test_rollout_resolves_staged_sources_before_native_dataset_load(tmp_path):
    Dataset.from_dict({"prompt": ["train-a", "train-b"]}).to_parquet(tmp_path / "train.parquet")
    Dataset.from_dict({"prompt": ["validation"]}).to_parquet(tmp_path / "val.parquet")
    source = {"uri": tmp_path.as_uri(), "identity": "pool@v1", "kind": "directory", "local_path": str(tmp_path)}
    cfg = OmegaConf.create(
        {
            "data": {
                "train_data": [{**source, "relative_path": "train.parquet"}],
                "val_data": [{**source, "relative_path": "val.parquet"}],
            }
        }
    )
    resolved = rollout_data_config(cfg)
    assert read_prompt_files(list(resolved.data.train_data))["prompt"] == ["train-a", "train-b"]
    assert read_prompt_files(list(resolved.data.val_data))["prompt"] == ["validation"]
    assert cfg.data.train_data[0].identity == "pool@v1"
