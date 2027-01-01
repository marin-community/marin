# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the SFT checkpoint-preparation step and its wiring into ``sft_step``."""
from __future__ import annotations

import builtins
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fray.current_client import set_current_client
from fray.types import ResourceConfig
from fsspec.implementations.local import LocalFileSystem
from levanter.models.llama_native_lm import NativeLlamaLmConfig
from levanter.optim.config import AdamConfig
from marin.execution.lazy import materialized_config
from safetensors.numpy import load, save
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from experiments.marin_tokenizer import inject_special_tokens
from experiments.sft.delphi_chat_template import DELPHI_RESERVED_TOKEN_RENAMES
from experiments.sft.launcher import DatasetSpec, HFModel, PreparedModel, SFTSpec, sft_step
from experiments.sft.prepare_checkpoint import (
    AnchorRowInit,
    CheckpointDir,
    HubCheckpoint,
    MeanRowInit,
    PrepareCheckpointConfig,
    _reinit_rows,
    _reinit_shard_bytes,
    _resolve_source,
    _Source,
    _target_shards,
    prepare_checkpoint_step,
    run_prepare_checkpoint,
)

# First fourteen added tokens from the pinned Delphi base tokenizer. Their order
# fixes the IDs used by the checkpoint preparation contract.
_LLAMA3_BASE_VOCAB_SIZE = 128000
_LLAMA3_SPECIAL_TOKENS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|reserved_special_token_0|>",
    "<|reserved_special_token_1|>",
    "<|finetune_right_pad_id|>",
    "<|reserved_special_token_2|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|python_tag|>",
    "<|reserved_special_token_3|>",
    "<|reserved_special_token_4|>",
    "<|reserved_special_token_5|>",
)
_EXPECTED_DELPHI_TOKENS = {
    128002: "<|start_think|>",
    128003: "<|end_think|>",
    128005: "<|tool_call|>",
    128011: "<|tool_call_end|>",
    128012: "<|tool_result|>",
    128013: "<|tool_result_end|>",
}
_EXPECTED_NATIVE_TOKENS = {
    128000: "<|begin_of_text|>",
    128001: "<|end_of_text|>",
    128004: "<|finetune_right_pad_id|>",
    128006: "<|start_header_id|>",
    128007: "<|end_header_id|>",
    128008: "<|eom_id|>",
    128009: "<|eot_id|>",
    128010: "<|python_tag|>",
}

_PREFIX = "gs://test-prefix"
_DATASET = DatasetSpec(
    slug="ds",
    hf_dataset_id="some-org/some-dataset",
    revision="main",
    adapter_kwargs=dict(conversation_column="messages"),
    weight=1.0,
)


@pytest.fixture(scope="module")
def delphi_base_tokenizer() -> PreTrainedTokenizerFast:
    base_vocab = {f"token_{token_id}": token_id for token_id in range(_LLAMA3_BASE_VOCAB_SIZE)}
    backend = Tokenizer(WordLevel(vocab=base_vocab, unk_token="token_0"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="token_0")
    tokenizer.add_special_tokens({"additional_special_tokens": list(_LLAMA3_SPECIAL_TOKENS)})
    return tokenizer


def _prepared_step(**overrides):
    kwargs = dict(
        name="checkpoints/base-prepared",
        version="2026.07.16",
        source=HubCheckpoint("some-org/base-model", "d" * 40),
        token_renames=DELPHI_RESERVED_TOKEN_RENAMES,
        row_init=MeanRowInit(token_ids=tuple(sorted(DELPHI_RESERVED_TOKEN_RENAMES)), seed=0),
    )
    kwargs.update(overrides)
    return prepare_checkpoint_step(**kwargs)


def _spec(model) -> SFTSpec:
    return SFTSpec(
        name="checkpoints/test-sft",
        version="2026.07.16-dev",
        model=model,
        chat_template="{% for m in messages %}{% generation %}{{ m['content'] }}{% endgeneration %}{% endfor %}",
        datasets=[_DATASET],
        optimizer=AdamConfig(learning_rate=1e-5),
        num_train_steps=1,
    )


def test_prepared_model_is_a_dependency_and_resolves_both_refs():
    """A PreparedModel makes the prep step a dep; init + tokenizer resolve to its output dir."""
    prep = _prepared_step()
    step = sft_step(_spec(PreparedModel(prep)), ResourceConfig.with_cpu())

    assert prep in step.deps
    prepared_path = prep.path(_PREFIX)
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf == prepared_path
    assert train_config.data.tokenizer == prepared_path


_HF_REF = "Qwen/Qwen3-0.6B@" + "c" * 40


def test_hf_model_mirrors_hub_ref_on_cpu_before_training():
    """A Hub HFModel adds a CPU download dep; init and the default tokenizer read its bucket copy."""
    step = sft_step(_spec(HFModel(_HF_REF)), ResourceConfig.with_cpu())

    mirror = next(d for d in step.deps if d.name != "documents/ds")
    assert mirror.name == "models/Qwen--Qwen3-0-6B--" + "c" * 40
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf == mirror.path(_PREFIX)
    assert train_config.data.tokenizer == mirror.path(_PREFIX)
    assert train_config.pad_tokenizer_to_match_model


def test_native_hf_model_skips_tokenizer_padding():
    source = HFModel(_HF_REF, tokenizer_path="org/tokenizer", model=NativeLlamaLmConfig())
    step = sft_step(_spec(source), ResourceConfig.with_cpu())
    config = materialized_config(step, _PREFIX).train_config
    assert config.data.tokenizer == source.tokenizer_path
    assert not config.pad_tokenizer_to_match_model


def test_hf_model_separate_tokenizer_path():
    """A distinct tokenizer_path is honored for the data tokenizer, not the init ref."""
    step = sft_step(_spec(HFModel(_HF_REF, tokenizer_path="org/tokenizer")), ResourceConfig.with_cpu())
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf.startswith(_PREFIX)
    assert train_config.data.tokenizer == "org/tokenizer"


def test_hf_model_bucket_path_loads_in_place():
    """A bucket-path HFModel adds no model dependency and is passed straight through."""
    path = "gs://bucket/models/qwen3"
    step = sft_step(_spec(HFModel(path)), ResourceConfig.with_cpu())

    assert [d.name for d in step.deps] == ["documents/ds"]
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf == path
    assert train_config.data.tokenizer == path


def test_hf_model_relative_local_dir_loads_in_place(tmp_path, monkeypatch):
    """A relative local directory shaped like ``org/model`` is loaded in place, not treated as a Hub repo."""
    monkeypatch.chdir(tmp_path)
    path = "checkpoints/prepared"
    (tmp_path / path).mkdir(parents=True)
    step = sft_step(_spec(HFModel(path)), ResourceConfig.with_cpu())

    assert [d.name for d in step.deps] == ["documents/ds"]
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf == path
    assert train_config.data.tokenizer == path


@pytest.mark.parametrize("model_ref", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B@main", "Qwen/Qwen3-0.6B@c1899de"])
def test_hf_model_rejects_unpinned_hub_ref(model_ref):
    """A Hub ref must name a full commit, so the mirror's address and identity cannot drift."""
    with pytest.raises(ValueError, match="pinned to a full commit sha"):
        HFModel(model_ref)


def test_hf_model_mirrors_hf_url_like_hub_ref():
    """An hf:// ref is the same Hub ref: it gets the same CPU mirror, not a Hub stream on the accelerator."""
    step = sft_step(_spec(HFModel("hf://" + _HF_REF)), ResourceConfig.with_cpu())

    mirror = next(d for d in step.deps if d.name != "documents/ds")
    assert mirror.name == "models/Qwen--Qwen3-0-6B--" + "c" * 40
    assert materialized_config(step, _PREFIX).train_config.initialize_from_hf == mirror.path(_PREFIX)


def test_hf_model_rejects_unpinned_hf_url():
    with pytest.raises(ValueError, match="pinned to a full commit sha"):
        HFModel("hf://Qwen/Qwen3-0.6B@main")


def test_fingerprint_tracks_preparation_inputs():
    """Identity changes when the renames / revision / seed change, and is stable otherwise."""
    base = _prepared_step().fingerprint()
    assert _prepared_step().fingerprint() == base  # deterministic

    renamed = _prepared_step(token_renames={**DELPHI_RESERVED_TOKEN_RENAMES, 128002: "<|other|>"})
    assert renamed.fingerprint() != base
    assert _prepared_step(source=HubCheckpoint("some-org/base-model", "f" * 40)).fingerprint() != base
    assert _prepared_step(source=CheckpointDir("gs://bucket/base-model")).fingerprint() != base
    delphi_ids = tuple(sorted(DELPHI_RESERVED_TOKEN_RENAMES))
    assert _prepared_step(row_init=MeanRowInit(token_ids=delphi_ids, seed=1)).fingerprint() != base
    assert _prepared_step(row_init=AnchorRowInit({128003: 4320})).fingerprint() != base


def test_prepare_resources_do_not_affect_identity():
    """Where the prep runs is a runtime choice, not part of the fingerprint."""
    base = _prepared_step().fingerprint()
    big = _prepared_step(resources=ResourceConfig.with_cpu(cpu=32, ram="256g"))
    assert big.fingerprint() == base


def test_override_path_adopts_existing_checkpoint():
    """override_path pins an existing prepared checkpoint (adopted, not recomputed)."""
    pinned = _prepared_step(override_path="gs://staged/base-prepared")
    assert pinned.path(_PREFIX) == "gs://staged/base-prepared"
    assert pinned.adopt_source == "gs://staged/base-prepared"

    step = sft_step(_spec(PreparedModel(pinned)), ResourceConfig.with_cpu())
    train_config = materialized_config(step, _PREFIX).train_config
    assert train_config.initialize_from_hf == "gs://staged/base-prepared"
    assert train_config.data.tokenizer == "gs://staged/base-prepared"


def test_reinit_rows_reseeds_only_target_rows():
    """``_reinit_rows`` changes exactly the target rows, preserves dtype, and is deterministic."""
    matrix = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    out = _reinit_rows(matrix, [2, 5], np.random.default_rng(0))

    assert out.dtype == matrix.dtype
    assert np.array_equal(matrix, np.arange(16 * 8, dtype=np.float32).reshape(16, 8))  # input untouched
    changed = {i for i in range(matrix.shape[0]) if not np.array_equal(out[i], matrix[i])}
    assert changed == {2, 5}
    assert np.array_equal(out, _reinit_rows(matrix, [2, 5], np.random.default_rng(0)))  # deterministic


def test_reinit_shard_bytes_reseeds_embeddings_and_round_trips_the_rest():
    """Only the embed/lm_head rows change; other tensors and the metadata survive the rewrite."""
    rng = np.random.default_rng(123)
    vocab, hidden = 16, 8
    tensors = {
        "model.embed_tokens.weight": rng.standard_normal((vocab, hidden), dtype=np.float32),
        "lm_head.weight": rng.standard_normal((vocab, hidden), dtype=np.float32),
        "model.layers.0.mlp.weight": rng.standard_normal((hidden, hidden), dtype=np.float32),
    }
    out = _reinit_shard_bytes(save(tensors, metadata={"format": "pt"}), ids=[2, 5], seed=0)

    reloaded = load(out)
    # A non-embedding tensor is round-tripped unchanged.
    assert np.array_equal(reloaded["model.layers.0.mlp.weight"], tensors["model.layers.0.mlp.weight"])
    # Exactly rows 2 and 5 of both embed and lm_head are reseeded.
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        changed = {i for i in range(vocab) if not np.array_equal(reloaded[name][i], tensors[name][i])}
        assert changed == {2, 5}, name
    # Deterministic for a given seed.
    assert _reinit_shard_bytes(save(tensors, metadata={"format": "pt"}), ids=[2, 5], seed=0) == out


def test_delphi_renames_produce_single_ids_on_local_llama_layout(delphi_base_tokenizer, tmp_path):
    assert delphi_base_tokenizer.convert_tokens_to_ids(list(_LLAMA3_SPECIAL_TOKENS)) == list(
        range(_LLAMA3_BASE_VOCAB_SIZE, _LLAMA3_BASE_VOCAB_SIZE + len(_LLAMA3_SPECIAL_TOKENS))
    )
    assert len(delphi_base_tokenizer.tokenize("<|start_think|>")) > 1
    plain_text = "token_1 token_2"
    plain_ids = delphi_base_tokenizer.encode(plain_text, add_special_tokens=False)

    output_dir = tmp_path / "prepared-tokenizer"
    inject_special_tokens(delphi_base_tokenizer, dict(DELPHI_RESERVED_TOKEN_RENAMES)).save_pretrained(output_dir)
    prepared = AutoTokenizer.from_pretrained(output_dir, local_files_only=True)

    assert prepared.encode(plain_text, add_special_tokens=False) == plain_ids
    for token_id, token_str in _EXPECTED_DELPHI_TOKENS.items():
        assert prepared.encode(token_str, add_special_tokens=False) == [token_id]
        assert prepared.decode([token_id]) == token_str
    for token_id, token_str in _EXPECTED_NATIVE_TOKENS.items():
        assert prepared.encode(token_str, add_special_tokens=False) == [token_id]
        assert prepared.decode([token_id]) == token_str


def _bf16_shard(tensors: dict[str, np.ndarray]) -> bytes:
    """A safetensors shard storing each float32 array as bfloat16 (its high 16 bits).

    ``safetensors.numpy`` cannot write bfloat16, so the header is built by hand.
    """
    header, payload, offset = {}, b"", 0
    for name, array in tensors.items():
        data = (array.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        payload += data
        offset += len(data)
    encoded = json.dumps(header).encode()
    return len(encoded).to_bytes(8, "little") + encoded + payload


def _bf16_rows(shard: bytes, name: str) -> np.ndarray:
    header_len = int.from_bytes(shard[:8], "little")
    entry = json.loads(shard[8 : 8 + header_len])[name]
    begin, end = entry["data_offsets"]
    start = 8 + header_len
    return np.frombuffer(shard[start + begin : start + end], dtype=np.uint16).reshape(entry["shape"])


def test_anchor_init_copies_bf16_lm_head_rows_from_a_local_checkpoint_dir(tmp_path):
    """Anchor init on a bf16 HF dir copies the LM-head rows exactly and every other file byte-for-byte."""
    rng = np.random.default_rng(0)
    vocab, hidden = 16, 8
    source = tmp_path / "base"
    source.mkdir()
    head_shard = _bf16_shard(
        {
            "lm_head.weight": rng.standard_normal((vocab, hidden), dtype=np.float32),
            "model.norm.weight": rng.standard_normal((hidden,), dtype=np.float32),
        }
    )
    embed_shard = _bf16_shard({"model.embed_tokens.weight": rng.standard_normal((vocab, hidden), dtype=np.float32)})
    (source / "model-00001-of-00002.safetensors").write_bytes(head_shard)
    (source / "model-00002-of-00002.safetensors").write_bytes(embed_shard)
    weight_map = {
        "lm_head.weight": "model-00001-of-00002.safetensors",
        "model.norm.weight": "model-00001-of-00002.safetensors",
        "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
    }
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (source / "tokenizer.json").write_text('{"model": "unchanged"}')

    output = tmp_path / "prepared"
    run_prepare_checkpoint(
        PrepareCheckpointConfig(
            source=CheckpointDir(str(source)),
            token_renames={},
            row_init=AnchorRowInit({12: 3, 13: 4}),
            output_path=str(output),
            resources=ResourceConfig.with_cpu(),
        )
    )

    before = _bf16_rows(head_shard, "lm_head.weight")
    prepared_shard = (output / "model-00001-of-00002.safetensors").read_bytes()
    after = _bf16_rows(prepared_shard, "lm_head.weight")
    np.testing.assert_array_equal(after[[12, 13]], before[[3, 4]])
    unchanged = [i for i in range(vocab) if i not in (12, 13)]
    np.testing.assert_array_equal(after[unchanged], before[unchanged])
    np.testing.assert_array_equal(
        _bf16_rows(prepared_shard, "model.norm.weight"), _bf16_rows(head_shard, "model.norm.weight")
    )
    for name in ("model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.json"):
        assert (output / name).read_bytes() == (source / name).read_bytes(), name


@pytest.mark.parametrize(
    "row_init", [AnchorRowInit({12: 3}), MeanRowInit(token_ids=(12,), seed=0)], ids=["anchor", "mean"]
)
def test_row_init_rejects_a_sharded_checkpoint_without_an_lm_head(tmp_path, row_init):
    """A tied model has no LM-head rows to seed; the step fails before submitting a preparation job."""
    source = tmp_path / "base"
    source.mkdir()
    embed = np.zeros((16, 8), dtype=np.float32)
    (source / "model-00001-of-00001.safetensors").write_bytes(_bf16_shard({"model.embed_tokens.weight": embed}))
    weight_map = {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    step = _prepared_step(source=CheckpointDir(str(source)), token_renames={}, row_init=row_init)
    submitted = []

    with set_current_client(SimpleNamespace(submit=submitted.append)):
        with pytest.raises(ValueError, match=r"lm_head\.weight"):
            step.run(materialized_config(step, str(tmp_path)))
    assert submitted == []


@pytest.mark.parametrize("spelling", ["absolute", "relative", "file_url"])
def test_prepare_from_local_checkpoint_dir_reseeds_rows_and_copies_the_rest(tmp_path, monkeypatch, spelling):
    """A local HF dir is prepared like a Hub repo: renamed tokenizer, reseeded rows, other files byte-equal.

    The directory may be spelled as a bare absolute path, a relative path or a ``file://`` URL.
    """
    rng = np.random.default_rng(0)
    vocab, hidden = 16, 8
    source = tmp_path / "base"
    backend = Tokenizer(WordLevel(vocab={f"token_{i}": i for i in range(vocab - 1)}, unk_token="token_0"))
    backend.pre_tokenizer = Whitespace()
    base_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="token_0")
    base_tokenizer.add_special_tokens({"additional_special_tokens": ["<|reserved_0|>"]})
    base_tokenizer.save_pretrained(source)
    (source / "original").mkdir()
    (source / "original" / "tokenizer.model").write_bytes(b"nested sentencepiece model")
    embed = {"model.embed_tokens.weight": rng.standard_normal((vocab, hidden), dtype=np.float32)}
    head = {
        "lm_head.weight": rng.standard_normal((vocab, hidden), dtype=np.float32),
        "model.norm.weight": rng.standard_normal((hidden,), dtype=np.float32),
    }
    (source / "model-00001-of-00003.safetensors").write_bytes(save(embed))
    (source / "model-00002-of-00003.safetensors").write_bytes(save(head))
    (source / "model-00003-of-00003.safetensors").write_bytes(
        save({"model.layers.0.mlp.weight": rng.standard_normal((hidden, hidden), dtype=np.float32)})
    )
    weight_map = {
        "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
        "lm_head.weight": "model-00002-of-00003.safetensors",
        "model.norm.weight": "model-00002-of-00003.safetensors",
        "model.layers.0.mlp.weight": "model-00003-of-00003.safetensors",
    }
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    monkeypatch.chdir(tmp_path)
    source_path = {"absolute": str(source), "relative": "base", "file_url": source.as_uri()}[spelling]

    output = tmp_path / "prepared"
    output.mkdir()  # StoragePath.upload_from does not create local parent dirs
    run_prepare_checkpoint(
        PrepareCheckpointConfig(
            source=CheckpointDir(source_path),
            token_renames={15: "<|start_think|>"},
            row_init=MeanRowInit(token_ids=(15,), seed=0),
            output_path=str(output),
            resources=ResourceConfig.with_cpu(),
        )
    )

    prepared = AutoTokenizer.from_pretrained(output, local_files_only=True)
    assert prepared.encode("<|start_think|>", add_special_tokens=False) == [15]
    reseeded = {
        **load((output / "model-00001-of-00003.safetensors").read_bytes()),
        **load((output / "model-00002-of-00003.safetensors").read_bytes()),
    }
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        before = {**embed, **head}[name]
        changed = {i for i in range(vocab) if not np.array_equal(reseeded[name][i], before[i])}
        assert changed == {15}, name
    np.testing.assert_array_equal(reseeded["model.norm.weight"], head["model.norm.weight"])
    for name in ("model-00003-of-00003.safetensors", "model.safetensors.index.json", "original/tokenizer.model"):
        assert (output / name).read_bytes() == (source / name).read_bytes(), name


def test_prepare_rejects_an_export_whose_index_names_a_missing_shard(tmp_path):
    """An incomplete export fails before the renamed tokenizer or anything else is published."""
    source = tmp_path / "base"
    backend = Tokenizer(WordLevel(vocab={f"token_{i}": i for i in range(15)}, unk_token="token_0"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="token_0").save_pretrained(source)
    head = {"lm_head.weight": np.zeros((16, 8), dtype=np.float32)}
    (source / "model-00002-of-00002.safetensors").write_bytes(save(head))
    weight_map = {
        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "lm_head.weight": "model-00002-of-00002.safetensors",
    }
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    output = tmp_path / "prepared"
    output.mkdir()

    with pytest.raises(ValueError, match=r"model-00001-of-00002\.safetensors"):
        run_prepare_checkpoint(
            PrepareCheckpointConfig(
                source=CheckpointDir(str(source)),
                token_renames={15: "<|start_think|>"},
                row_init=MeanRowInit(token_ids=(15,), seed=0),
                output_path=str(output),
                resources=ResourceConfig.with_cpu(),
            )
        )
    assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    "make_init", [lambda: MeanRowInit((-1,), 0), lambda: AnchorRowInit({-1: 3})], ids=["mean", "anchor"]
)
def test_row_init_rejects_negative_token_ids(make_init):
    """numpy would read a negative id as a row from the end and silently overwrite it."""
    with pytest.raises(ValueError, match="nonnegative"):
        make_init()


class _RangedReadsOnly(LocalFileSystem):
    """Serves only byte-ranged ``cat_file`` reads, the way a cross-region guard charges only those bytes.

    A whole-file ``open`` (which the guard charges for the full file) fails.
    """

    def open(self, path, mode="rb", **kwargs):
        raise AssertionError(f"whole-file open of {path}")

    def cat_file(self, path, start=None, end=None, **kwargs):
        assert start is not None and end is not None, f"unranged read of {path}"
        with builtins.open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start)


def test_single_file_checkpoint_header_is_read_with_ranged_reads(tmp_path):
    """The pre-submit check reads only the safetensors header, not the whole single-file checkpoint."""
    tensors = {name: np.zeros((16, 8), dtype=np.float32) for name in ("model.embed_tokens.weight", "lm_head.weight")}
    (tmp_path / "model.safetensors").write_bytes(save(tensors))
    listed = _resolve_source(CheckpointDir(str(tmp_path)))
    source = _Source(_RangedReadsOnly(), listed.root, listed.files)

    assert _target_shards(source, ("model.embed_tokens.weight", "lm_head.weight")) == {"model.safetensors"}
