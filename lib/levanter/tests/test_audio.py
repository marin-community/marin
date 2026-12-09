# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from itertools import islice

import numpy as np
import pytest
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import WhisperProcessor

from levanter.data.audio import AudioDatasetSourceConfig, AudioIODatasetConfig, BatchAudioProcessor
from levanter.store.cache import SerialCacheWriter
from levanter.testing.helpers import skip_if_no_soundlibs
from levanter.tokenizers import load_tokenizer


pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def audio_dataset_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("speech")
    waveform = np.sin(np.arange(1600, dtype=np.float32) * 0.1)
    dataset = Dataset.from_dict(
        {
            "audio": [{"array": waveform, "sampling_rate": 16000} for _ in range(10)],
            "text": [f"sample {i}" for i in range(10)],
        }
    )
    dataset.to_parquet(path / "validation.parquet")
    return str(path)


@pytest.fixture(scope="module")
def batch_processor():
    path = snapshot_download(
        "openai/whisper-tiny",
        revision="169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        allow_patterns=["preprocessor_config.json", "tokenizer*.json", "special_tokens_map.json", "normalizer.json"],
        token=False,
    )
    return BatchAudioProcessor(WhisperProcessor.from_pretrained(path), load_tokenizer(path), max_length=1024)


@skip_if_no_soundlibs
def test_whisper_batch_processor(batch_processor, audio_dataset_path):
    config = AudioDatasetSourceConfig(id=audio_dataset_path, text_key="text")
    result = batch_processor(list(islice(config.doc_iterator("validation"), 4)))
    assert len(result) == 4
    assert np.isfinite(result[0]["input_features"]).all()


@pytest.mark.parametrize("sharded", [False, True])
@skip_if_no_soundlibs
def test_hf_audio_loading(audio_dataset_path, sharded):
    config = AudioDatasetSourceConfig(id=audio_dataset_path, text_key="text")
    rows = config.get_shard_source("validation") if sharded else config.doc_iterator("validation")
    examples = list(rows)
    assert [text for _, _, text in examples] == [f"sample {i}" for i in range(10)]
    for audio, sampling_rate, _ in examples:
        assert len(audio) == 1600
        assert sampling_rate == 16000


@skip_if_no_soundlibs
def test_hf_audio_serial_cache(audio_dataset_path, batch_processor, tmp_path):
    config = AudioIODatasetConfig(id=audio_dataset_path, text_key="text")
    with SerialCacheWriter(str(tmp_path), batch_processor.output_exemplar) as writer:
        for example in config.get_shard_source("validation"):
            writer.write_batch(batch_processor([example]))

    for ex in writer.result().get_batch_sync(list(range(10))):
        assert ex["input_features"].shape == (80, 3000)
        assert ex["input_ids"].shape == (1024,)
        assert ex["attention_mask"].shape == (1024,)


@skip_if_no_soundlibs
def test_metadata_works(batch_processor):
    assert batch_processor.metadata["processor"]["sampling_rate"] == 16000
