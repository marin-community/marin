# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
from pathlib import Path

import huggingface_hub
import pytest
from rigging.filesystem.storage_path import StoragePath

from levanter.compat.hf_checkpoints import _patch_hf_hub_download, load_tokenizer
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
