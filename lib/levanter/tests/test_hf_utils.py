# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
from pathlib import Path

import huggingface_hub
import pytest
from rigging.filesystem.storage_path import StoragePath
from tokenizers import Tokenizer, decoders, normalizers
from tokenizers.models import Unigram
from transformers import PreTrainedTokenizerFast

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


@pytest.fixture
def byte_fallback_tokenizer(tmp_path):
    pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{byte:02X}>" for byte in range(256)]
    pieces += ["▁", "▁.", "▁this", "▁is", "▁hello", "▁" * 12, "ными"]
    backend = Tokenizer(Unigram([(piece, -1.0) for piece in pieces], unk_id=0, byte_fallback=True))
    backend.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    backend.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tokenizer.save_pretrained(tmp_path)
    return load_tokenizer(str(tmp_path))


def test_byte_length_of_token(byte_fallback_tokenizer):
    tok = byte_fallback_tokenizer
    for token, token_id in tok.get_vocab().items():
        if token_id in tok.all_special_ids:
            expected_length = 0
        elif token.startswith("<0x"):
            expected_length = 1
        else:
            expected_length = len(token.replace("▁", " ").encode("utf-8"))
        assert byte_length_of_token(tok, token_id) == expected_length, token


def test_byte_length_of_token_multi(byte_fallback_tokenizer):
    text = "👍你好"
    tokens = byte_fallback_tokenizer.encode(text, add_special_tokens=False)
    # SentencePiece inserts a leading space before the byte fallback tokens.
    assert byte_fallback_tokenizer.convert_ids_to_tokens(tokens[0]) == "▁"
    assert sum(byte_length_of_token(byte_fallback_tokenizer, i) for i in tokens[1:]) == len(text.encode("utf-8"))


def test_byte_length_of_token_gpt2(local_gpt2_tokenizer):
    tok = local_gpt2_tokenizer
    space_prefixed_token = tok.get_vocab()["Ġthe"]
    assert byte_length_of_token(tok, space_prefixed_token) == len(" the".encode("utf-8"))
    assert byte_length_of_token(tok, tok.eos_token_id) == 0
