# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import tempfile
from pathlib import Path

import pytest
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer as HfBaseTokenizer

from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import levanter.tracker.tracker_fns as tracker_fns
from levanter.testing.chat_templates import MULTI_TOOL_TEMPLATE
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import HfMarinTokenizer, load_tokenizer


@pytest.fixture(scope="session")
def local_gpt2_tokenizer(tmp_path_factory):
    """Load a GPT2 MarinTokenizer from a local directory to avoid network downloads."""
    source_dir = Path(__file__).parent
    output_dir = tmp_path_factory.mktemp("gpt2_tokenizer")
    tmpdir = stage_gpt2_tokenizer(source_dir, output_dir)
    return load_tokenizer(str(tmpdir))


@pytest.fixture(scope="session")
def local_gpt2_tokenizer_path(tmp_path_factory) -> str:
    """Path to a local GPT-2 tokenizer directory.

    Lets HF roundtrip tests build an ``HfLmCheckpointConverter`` with a local
    tokenizer (and no ``reference_checkpoint``) so they never reach the Hub.
    """
    source_dir = Path(__file__).parent
    output_dir = tmp_path_factory.mktemp("gpt2_tokenizer")
    return str(stage_gpt2_tokenizer(source_dir, output_dir))


@pytest.fixture
def local_gpt2_reference(tmp_path, monkeypatch):
    """Resolve the exporter's default `gpt2` reference to a local HF directory."""
    checkpoint = tmp_path / "gpt2"
    checkpoint.mkdir()
    stage_gpt2_tokenizer(Path(__file__).parent, checkpoint)
    monkeypatch.chdir(tmp_path)
    return str(checkpoint)


@pytest.fixture(scope="session")
def public_marin_tokenizer_path() -> str:
    return snapshot_download(
        "marin-community/marin-tokenizer",
        revision="a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2",
        allow_patterns=["tokenizer*.json", "special_tokens_map.json", "chat_template.jinja"],
        token=False,
    )


@pytest.fixture(scope="session")
def local_chat_tokenizer_path(tmp_path_factory, local_gpt2_tokenizer_path) -> str:
    """Byte-level chat tokenizer with distinct BOS, EOS and end-of-turn tokens."""
    path = tmp_path_factory.mktemp("chat_tokenizer")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(local_gpt2_tokenizer_path) / "tokenizer.json"),
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
        extra_special_tokens=["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        chat_template=MULTI_TOOL_TEMPLATE,
    )
    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single="<|begin_of_text|> $A", special_tokens=[(tokenizer.bos_token, tokenizer.bos_token_id)]
    )
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def local_gpt2_marin_tokenizer(tmp_path_factory) -> HfMarinTokenizer:
    """Load a GPT2 MarinTokenizer from a local JSON file to avoid network downloads."""

    test_dir = Path(__file__).parent
    tmpdir = tmp_path_factory.mktemp("gpt2_marin_tok")
    shutil.copy(test_dir / "gpt2_tokenizer.json", tmpdir / "tokenizer.json")
    shutil.copy(test_dir / "gpt2_tokenizer_config.json", tmpdir / "tokenizer_config.json")

    tok = HfBaseTokenizer.from_file(str(tmpdir / "tokenizer.json"))

    # GPT-2 uses <|endoftext|> as both BOS and EOS
    vocab = tok.get_vocab()
    eos_token = "<|endoftext|>"
    eos_id = vocab.get(eos_token)

    all_special_ids = [eos_id] if eos_id is not None else []

    return HfMarinTokenizer(
        _tokenizer=tok,
        _name_or_path=str(tmpdir),
        _local_files_path=str(tmpdir),
        _bos_id=None,
        _eos_id=eos_id,
        _pad_id=None,
        _bos_token=None,
        _eos_token=eos_token,
        _chat_template=None,
        _vocab_size=tok.get_vocab_size(),
        _all_special_ids=all_special_ids,
        _id_to_token={v: k for k, v in vocab.items()},
        _vocab=vocab,
    )


@pytest.fixture(autouse=True)
def _configure_marin_prefix():
    """Set MARIN_PREFIX to a temp directory for tests that rely on it."""
    if "MARIN_PREFIX" in os.environ:
        yield
        return

    with tempfile.TemporaryDirectory(prefix="marin_prefix") as temp_dir:
        os.environ["MARIN_PREFIX"] = temp_dir
        yield
        del os.environ["MARIN_PREFIX"]


# The training entry points install a process-global tracker through `levanter.trainer.initialize`.
@pytest.fixture(autouse=True)
def _isolate_global_tracker(monkeypatch):
    monkeypatch.setattr(tracker_fns, "_global_tracker", None)
