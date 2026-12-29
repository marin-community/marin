# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
from pathlib import Path

import huggingface_hub
import pytest
from rigging.filesystem.storage_path import StoragePath
from transformers import GPT2Config as HfGpt2Config

from levanter.compat.hf_checkpoints import (
    HfLmCheckpointConverter,
    _load_hf_config,
    _patch_hf_hub_download,
    _stage_fsspec_config_with_retry,
    _stage_fsspec_tokenizer,
    load_tokenizer,
)
from levanter.models.gpt2 import Gpt2Config
from levanter.utils.hf_utils import byte_length_of_token


def test_load_tokenizer_in_memory_fs():
    # sort of like a gs:// path insasmuch as it uses fsspec machinery
    directory_of_this_test = os.path.dirname(os.path.abspath(__file__))
    StoragePath("memory://foo/tokenizer.json").upload_from(f"{directory_of_this_test}/gpt2_tokenizer.json")
    StoragePath("memory://foo/tokenizer_config.json").upload_from(
        f"{directory_of_this_test}/gpt2_tokenizer_config.json"
    )

    StoragePath("memory://foo/config.json").write_text(
        """{
     "model_type": "gpt2",
     "vocab_size": 5027
     }"""
    )
    tokenizer = load_tokenizer("memory://foo/")
    assert len(tokenizer) == 5027


def test_load_tokenizers_backend_from_memory_fs(tmp_path):
    directory_of_this_test = os.path.dirname(os.path.abspath(__file__))
    checkpoint = "memory://tokenizers-backend-checkpoint"
    StoragePath(f"{checkpoint}/tokenizer.json").upload_from(f"{directory_of_this_test}/gpt2_tokenizer.json")
    StoragePath(f"{checkpoint}/tokenizer_config.json").write_text(
        """{
        "tokenizer_class": "TokenizersBackend",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>"
        }"""
    )
    StoragePath(f"{checkpoint}/model.safetensors").write_bytes(b"must not be staged")

    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    _stage_fsspec_tokenizer(checkpoint, str(staged_dir), trust_remote_code=False)
    tokenizer = load_tokenizer(checkpoint)

    assert (staged_dir / "tokenizer.json").is_file()
    assert (staged_dir / "tokenizer_config.json").is_file()
    assert not (staged_dir / "model.safetensors").exists()
    assert len(tokenizer) == 5027
    assert tokenizer.eos_token_id == 5026


def test_hf_hub_download_handles_long_fsspec_url():
    checkpoint = "memory://" + "long-checkpoint-segment-" * 16
    StoragePath(f"{checkpoint}/config.json").write_text('{"model_type": "gpt2"}')

    with _patch_hf_hub_download() as download:
        local_path = Path(download(checkpoint, "config.json"))
        assert local_path.read_text() == '{"model_type": "gpt2"}'
        assert max(len(part) for part in local_path.parts) < 256


def test_load_hf_config_from_memory_fs(tmp_path):
    checkpoint = "memory://hf-config-checkpoint"
    StoragePath(f"{checkpoint}/config.json").write_text(
        """{
        "model_type": "gpt2",
        "n_embd": 48,
        "n_head": 4,
        "n_layer": 2,
        "vocab_size": 5027
        }"""
    )
    StoragePath(f"{checkpoint}/model.safetensors").write_bytes(b"must not be staged")

    staged_dir = tmp_path / "config"
    staged_dir.mkdir()
    _stage_fsspec_config_with_retry(checkpoint, str(staged_dir), trust_remote_code=False)
    inferred = _load_hf_config(
        checkpoint,
        revision=None,
        trust_remote_code=False,
    )
    converter = HfLmCheckpointConverter(
        Gpt2Config,
        reference_checkpoint=checkpoint,
        HfConfigClass=HfGpt2Config,
        tokenizer=object(),
    )
    explicit = converter.hf_config_from_hf_checkpoint()

    assert isinstance(inferred, HfGpt2Config)
    assert isinstance(explicit, HfGpt2Config)
    assert inferred.n_embd == explicit.n_embd == 48
    assert inferred.vocab_size == explicit.vocab_size == 5027
    assert (staged_dir / "config.json").is_file()
    assert not (staged_dir / "model.safetensors").exists()


def test_load_hf_config_requires_root_config():
    checkpoint = "memory://nested-hf-config-checkpoint"
    StoragePath(f"{checkpoint}/nested/config.json").write_text('{"model_type": "gpt2"}')

    with pytest.raises(FileNotFoundError, match="No root config.json"):
        _load_hf_config(
            checkpoint,
            revision=None,
            trust_remote_code=False,
        )


def test_load_hf_config_rejects_revision_for_url():
    with pytest.raises(ValueError, match="Revisions not supported for explicit URLs"):
        _load_hf_config(
            "memory://revisioned-hf-config-checkpoint",
            revision="main",
            trust_remote_code=False,
        )


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_load_tokenizer_with_unrecognized_beam_config(tmp_path, trust_remote_code):
    shutil.copyfile(Path(__file__).with_name("gpt2_tokenizer.json"), tmp_path / "tokenizer.json")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend"}))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "beam",
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                    "full_attention": None,
                },
                "layer_types": ["sliding_attention", "full_attention"],
            }
        )
    )

    tokenizer = load_tokenizer(str(tmp_path), trust_remote_code=trust_remote_code)
    token_ids = tokenizer.encode("hello", add_special_tokens=False)
    assert tokenizer.decode(token_ids) == "hello"


def test_load_tokenizer_honors_auto_map_with_generic_class(tmp_path):
    shutil.copyfile(Path(__file__).with_name("gpt2_tokenizer.json"), tmp_path / "tokenizer.json")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "beam"}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TokenizersBackend",
                "auto_map": {"AutoTokenizer": [None, "custom_tokenizer.CustomTokenizer"]},
            }
        )
    )
    (tmp_path / "custom_tokenizer.py").write_text(
        "from transformers import PreTrainedTokenizerFast\n"
        "\n"
        "class CustomTokenizer(PreTrainedTokenizerFast):\n"
        "    def encode(self, text, *args, **kwargs):\n"
        "        if text == 'hello':\n"
        "            return [0]\n"
        "        return super().encode(text, *args, **kwargs)\n"
    )

    tokenizer = load_tokenizer(str(tmp_path), trust_remote_code=True)
    assert tokenizer.encode("hello", add_special_tokens=False) == [0]


def test_model_info_patch_for_fsspec_urls():
    """transformers calls model_info() in _patch_mistral_regex to check if a model is a base Mistral model."""

    with _patch_hf_hub_download():
        # This should NOT raise or make a network call - it should return a mock
        result = huggingface_hub.hf_api.model_info("memory://some/path")
        assert result.id == "monkeypatched"
        assert result.tags is None


@pytest.fixture(scope="module")
def llama_tokenizer():
    path = huggingface_hub.snapshot_download(
        "NousResearch/Llama-2-7b-hf",
        revision="8efe6c9b93655b934e27bd9981e3ec13e55aee9d",
        allow_patterns=["config.json", "tokenizer*.json", "tokenizer.model", "special_tokens_map.json"],
        token=False,
    )
    return load_tokenizer(path, trust_remote_code=False)


def test_byte_length_of_token(llama_tokenizer):
    tok = llama_tokenizer
    for token, token_id in tok.get_vocab().items():
        if token_id in tok.all_special_ids:
            expected_length = 0
        elif token.startswith("<0x"):
            expected_length = 1
        else:
            expected_length = len(token.replace("▁", " ").encode("utf-8"))
        assert byte_length_of_token(tok, token_id) == expected_length, token


def test_byte_length_of_token_multi(llama_tokenizer):
    text = "👍你好"
    tokens = llama_tokenizer.encode(text, add_special_tokens=False)
    # SentencePiece inserts a leading space before the byte fallback tokens.
    assert llama_tokenizer.convert_ids_to_tokens(tokens[0]) == "▁"
    assert sum(byte_length_of_token(llama_tokenizer, i) for i in tokens[1:]) == len(text.encode("utf-8"))


def test_byte_length_of_token_gpt2(local_gpt2_tokenizer):
    tok = local_gpt2_tokenizer
    space_prefixed_token = tok.get_vocab()["Ġthe"]
    assert byte_length_of_token(tok, space_prefixed_token) == len(" the".encode("utf-8"))
    assert byte_length_of_token(tok, tok.eos_token_id) == 0
