# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self
from unittest.mock import patch

import equinox as eqx
import fsspec
import huggingface_hub
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import pytest
import safetensors
import transformers
from huggingface_hub.utils import LocalEntryNotFoundError
from chex import assert_trees_all_close, assert_trees_all_equal
from haliax import Axis
from haliax.state_dict import ModuleWithStateDictSerialization, to_torch_compatible_state_dict, with_prefix
from iris.cluster.types import Entrypoint
from iris.jax.multigpu import IRIS_MULTIGPU_PROCESS_INDEX_ENV, MultiGpuHook
from jax.experimental import multihost_utils
from jax.random import PRNGKey
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from levanter.testing.helpers import skip_if_no_torch
from rigging.filesystem.storage_path import StoragePath
from rigging.port_lease import allocate_tcp_port
from rigging.tunnel import terminate_process_group
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config as HfGpt2Config
from transformers import PreTrainedTokenizerFast
from transformers import ViTConfig as HfViTConfig

import levanter.compat.hf_export as hf_export
import levanter.compat.hf_checkpoints as hf_checkpoints
from levanter.compat.hf_checkpoints import (
    SAFE_TENSORS_INDEX_NAME,
    SAFE_TENSORS_MODEL,
    ModelWithHfSerializationMixin,
    VisionModelWithHfSerializationMixin,
    HfLmCheckpointConverter,
    HfVisionCheckpointConverter,
    _causal_lm_architecture_name,
    _convert_to_jnp,
)
from levanter.compat.hf_config import RepoRef
from levanter.compat.hf_hub import load_tokenizer
from levanter.models.gpt2 import Gpt2Config, Gpt2LMHeadModel
from levanter.models.qwen import Qwen3Config
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices
from levanter.testing.helpers import use_test_mesh
from levanter.testing.tokenizer import llama3_style_chat_tokenizer
from levanter.utils.byte_budget import HostByteBudget

SAMPLING_DEFAULTS = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
DERIVED_GENERATION_CONFIG = {"bos_token_id": 1, "eos_token_id": [2, 3], **SAMPLING_DEFAULTS}


@skip_if_no_torch
def test_conversion_to_jnp_bfloat16():
    import torch  # noqa: PLC0415  # optional dep: torch

    x = torch.arange(10, dtype=torch.bfloat16) / 3.14
    with pytest.raises(TypeError):
        x.cpu().numpy()

    x_jnp = _convert_to_jnp(x, None)
    assert x_jnp.dtype == jnp.bfloat16
    assert x_jnp.shape == x.shape
    assert_trees_all_close(x_jnp, jnp.arange(10, dtype=jnp.bfloat16) / 3.14)


def test_save_sharded_checkpoints(local_gpt2_tokenizer_path, monkeypatch):
    uploaded = {}

    def upload_file(*, path_or_fileobj, path_in_repo, **kwargs):
        uploaded[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def upload_folder(*, folder_path, **kwargs):
        uploaded.update({path.name: path.read_bytes() for path in Path(folder_path).iterdir() if path.is_file()})

    monkeypatch.setattr(hf_checkpoints, "repo_exists", lambda *args, **kwargs: True)
    monkeypatch.setattr(huggingface_hub, "upload_file", upload_file)
    monkeypatch.setattr(huggingface_hub, "upload_folder", upload_folder)
    nano_config = Gpt2Config(
        hidden_dim=64,
        num_heads=2,
        num_layers=2,
        resid_pdrop=0.0,
        use_flash_attention=False,
        tokenizer=local_gpt2_tokenizer_path,
    )
    converter = replace(nano_config.hf_checkpoint_converter(), reference_checkpoint=None)

    mp = jmp.get_policy("f32")

    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "unrelated.txt").write_text("Keep existing files out of HF uploads.")
        with use_test_mesh():
            nano_model = Gpt2LMHeadModel.init(converter.Vocab, nano_config, key=PRNGKey(3))
            nano_model = mp.cast_to_param(nano_model)

            converter.save_pretrained(nano_model, tmpdir, max_shard_size=1024, upload_to_hf="test/export")

        assert uploaded == {
            path.name: path.read_bytes() for path in Path(tmpdir).iterdir() if path.name != "unrelated.txt"
        }

        # make sure we saved a few different files

        assert len(glob.glob(tmpdir + "/*.safetensors")) > 1

        with use_test_mesh():
            loaded_model = converter.load_pretrained(
                Gpt2LMHeadModel, ref=tmpdir, config=nano_model.config, dtype=mp.param_dtype
            )

        assert loaded_model.config == nano_model.config
        assert loaded_model.Vocab == nano_model.Vocab

        assert_trees_all_equal(
            nano_model,
            loaded_model,
        )


@pytest.mark.parametrize("attributes", [None, "*.blob filter=lfs diff=lfs merge=lfs -text\n"])
@pytest.mark.parametrize("max_shard_size", [4096, 10**9])
def test_url_reference_export_copies_code_and_preserves_trained_weights(
    tmp_path, local_gpt2_tokenizer_path, attributes, max_shard_size
):
    # Reference code must not replace trained weights or their shard index.
    config = Gpt2Config(
        hidden_dim=16, num_heads=2, num_layers=1, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    reference = StoragePath("memory://hf-reference") / uuid.uuid4().hex
    (reference / "configuration_custom.py").write_bytes(b"CUSTOM_ARCHITECTURE = True\n")
    (reference / "nested/modeling_custom.py").write_bytes(b"CUSTOM_MODEL = True\n")
    (reference / ".git/config").write_bytes(b"git metadata")
    (reference / ".verified-copy-manifest.json").write_bytes(b'{"files": ["initializer weights"]}')
    (reference / ".cache_metadata.json").write_bytes(b'{"source_revision": "initializer"}')
    (reference / "reference-weights.safetensors").write_bytes(b"stale weights")
    (reference / "pytorch_model.bin").write_bytes(b"stale torch weights")
    (reference / "pytorch_model-00001-of-00002.bin").write_bytes(b"stale torch shard")
    (reference / SAFE_TENSORS_INDEX_NAME).write_bytes(
        json.dumps({"weight_map": {"transformer.wte.weight": "reference-weights.safetensors"}}).encode(),
    )
    (reference / "weights.blob").write_bytes(b"LFS weights")
    if attributes is not None:
        (reference / ".gitattributes").write_bytes(attributes.encode())

    converter = replace(config.hf_checkpoint_converter(), reference_checkpoint=RepoRef(str(reference)))
    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(23))
        (reference / "config.json").write_bytes(config.to_hf_config(model.Vocab.size).to_json_string().encode())
        converter.save_pretrained(model, str(tmp_path), max_shard_size=max_shard_size, save_reference_code=True)
        restored = converter.load_pretrained(Gpt2LMHeadModel, ref=str(tmp_path), config=config)
        assert_trees_all_equal(model, restored)

    assert (tmp_path / "configuration_custom.py").read_bytes() == b"CUSTOM_ARCHITECTURE = True\n"
    assert (tmp_path / "nested/modeling_custom.py").read_bytes() == b"CUSTOM_MODEL = True\n"
    assert not (tmp_path / ".git/config").exists()
    assert not (tmp_path / ".verified-copy-manifest.json").exists()
    assert not (tmp_path / ".cache_metadata.json").exists()
    assert not (tmp_path / "reference-weights.safetensors").exists()
    assert not (tmp_path / "pytorch_model.bin").exists()
    assert not (tmp_path / "pytorch_model-00001-of-00002.bin").exists()
    if max_shard_size == 10**9:
        assert not (tmp_path / SAFE_TENSORS_INDEX_NAME).exists()
    if attributes is not None:
        assert not (tmp_path / "weights.blob").exists()


@pytest.mark.parametrize("save_tokenizer", [True, False])
@pytest.mark.parametrize("reference_kind", ["local", "memory", "hub", "missing"])
@pytest.mark.parametrize("override", [None, {"eos_token_id": [3, 5]}])
def test_export_preserves_reference_generation_config(
    tmp_path, local_gpt2_tokenizer_path, monkeypatch, reference_kind, override, save_tokenizer
):
    config = Gpt2Config(
        hidden_dim=16, num_heads=2, num_layers=1, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    original = {"eos_token_id": [1, 2], "temperature": 0.7, "do_sample": True}
    reference = StoragePath(str(tmp_path / "reference"))
    ref = None
    if reference_kind == "memory":
        reference = StoragePath("memory://generation-reference") / uuid.uuid4().hex
    elif reference_kind == "hub":
        revision = "a" * 40
        ref = RepoRef("test/reference", revision)
        monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
        reference = StoragePath(str(tmp_path / "models--test--reference" / "snapshots" / revision))
    if reference_kind != "missing":
        (reference / "generation_config.json").write_bytes(json.dumps(original).encode())
        # The reference ships the exported tokenizer, so its token ids name the same tokens.
        for filename in ("tokenizer.json", "tokenizer_config.json"):
            (reference / filename).write_bytes((Path(local_gpt2_tokenizer_path) / filename).read_bytes())
    else:
        Path(str(reference)).mkdir()
    converter = replace(config.hf_checkpoint_converter(), reference_checkpoint=ref or RepoRef(str(reference)))
    output = tmp_path / "output"
    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(23))
        converter.save_pretrained(
            model,
            str(output),
            save_reference_code=False,
            generation_config=override,
            generation_config_defaults=SAMPLING_DEFAULTS,
            save_tokenizer=save_tokenizer,
        )
    saved = json.loads((output / "generation_config.json").read_text())
    preserved = override if override is not None else (None if reference_kind == "missing" else original)
    if preserved is not None:
        for key, value in preserved.items():
            if key == "eos_token_id":
                expected_ids = {value} if isinstance(value, int) else set(value)
                assert set(saved[key]).issuperset(expected_ids)
            else:
                assert saved[key] == value
    assert saved["do_sample"] is True


REFERENCE_VOCAB = {"[UNK]": 0, "<|begin_of_text|>": 1, "<|end_of_text|>": 2, "<|eot_id|>": 3}


@pytest.mark.parametrize(
    ("reference_vocab", "extra_eos", "reference_generation_config", "expected"),
    [
        pytest.param(
            {**REFERENCE_VOCAB, "<|reserved_0|>": 4},
            None,
            {"bos_token_id": 1, "eos_token_id": 2, "suppress_tokens": [4], "temperature": 0.3},
            DERIVED_GENERATION_CONFIG,
            id="same-stop-ids-other-vocabulary",
        ),
        pytest.param(
            None,
            None,
            {"eos_token_id": 2, "temperature": 0.3},
            DERIVED_GENERATION_CONFIG,
            id="reference-without-tokenizer",
        ),
        pytest.param(
            REFERENCE_VOCAB,
            None,
            {"eos_token_id": 2, "temperature": 0.3},
            {**DERIVED_GENERATION_CONFIG, "temperature": 0.3},
            id="exported-tokenizer-extends-reference",
        ),
        pytest.param(
            REFERENCE_VOCAB,
            "<other-stop>",
            {"eos_token_id": 4, "temperature": 0.3},
            DERIVED_GENERATION_CONFIG,
            id="added-eos-becomes-hello",
        ),
        pytest.param(
            REFERENCE_VOCAB,
            "hello",
            {"eos_token_id": 4, "temperature": 0.3},
            {**DERIVED_GENERATION_CONFIG, "eos_token_id": [2, 3, 4], "temperature": 0.3},
            id="matching-added-eos",
        ),
        pytest.param(
            REFERENCE_VOCAB,
            None,
            {"eos_token_id": 2, "pad_token_id": 4, "temperature": 0.3},
            {**DERIVED_GENERATION_CONFIG, "temperature": 0.3},
            id="unmapped-pad-becomes-hello",
        ),
        pytest.param(
            REFERENCE_VOCAB,
            None,
            {"eos_token_id": 2, "suppress_tokens": [4], "temperature": 0.3},
            DERIVED_GENERATION_CONFIG,
            id="unmapped-suppression-becomes-hello",
        ),
    ],
)
def test_export_preserves_reference_generation_config_only_for_its_vocabulary(
    tmp_path, reference_vocab, extra_eos, reference_generation_config, expected
):
    reference = tmp_path / "reference"
    reference.mkdir()
    if reference_vocab is not None:
        PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab=reference_vocab, unk_token="[UNK]")), unk_token="[UNK]"
        ).save_pretrained(reference)
        if extra_eos is not None:
            metadata = reference / "tokenizer_config.json"
            metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "eos_token": extra_eos}))
    (reference / "generation_config.json").write_text(json.dumps(reference_generation_config))
    training_tokenizer = tmp_path / "training_tokenizer"
    llama3_style_chat_tokenizer().save_pretrained(training_tokenizer)
    config = Qwen3Config(
        hidden_dim=16,
        intermediate_dim=32,
        num_heads=2,
        num_kv_heads=2,
        num_layers=1,
        max_seq_len=32,
        tokenizer=str(training_tokenizer),
    )
    converter = config.hf_checkpoint_converter(str(reference))
    # The export must compare the original vocabulary before it replaces the tokenizer.
    output = reference
    with use_test_mesh():
        model = config.build(converter.Vocab, key=PRNGKey(0))
        converter.save_pretrained(
            model, str(output), save_reference_code=False, generation_config_defaults=SAMPLING_DEFAULTS
        )

    assert json.loads((output / "generation_config.json").read_text()) == expected


def test_export_repairs_unmapped_padding_and_preserves_generation_config(tmp_path):
    tokenizer = llama3_style_chat_tokenizer()
    tokenizer.pad_token = "[UNK]"
    reference = tmp_path / "reference"
    tokenizer.save_pretrained(reference)
    # Llama 2 sets the padding ID one past the last token in its vocabulary.
    original = {"pad_token_id": len(tokenizer), "eos_token_id": 2, "temperature": 0.9, "top_p": 0.6}
    (reference / "generation_config.json").write_text(json.dumps(original))
    config = Gpt2Config(hidden_dim=16, num_heads=2, num_layers=1, use_flash_attention=False)
    converter = config.hf_checkpoint_converter(str(reference))
    output = tmp_path / "output"
    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(23))
        converter.save_pretrained(
            model, str(output), save_reference_code=False, generation_config_defaults=SAMPLING_DEFAULTS
        )

    saved = json.loads((output / "generation_config.json").read_text())
    assert saved["pad_token_id"] == json.loads((output / "config.json").read_text())["pad_token_id"] == 0
    assert (saved["temperature"], saved["top_p"]) == (0.9, 0.6)


@pytest.mark.parametrize("missing", ["generation_config.json", "tokenizer.json"])
def test_export_preserves_weights_on_generation_config_read_error(
    tmp_path, local_gpt2_tokenizer_path, monkeypatch, missing
):
    config = Gpt2Config(
        hidden_dim=16, num_heads=2, num_layers=1, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    converter = replace(
        config.hf_checkpoint_converter(), reference_checkpoint=RepoRef("test/reference", "pinned-revision")
    )

    generation = tmp_path / "generation_config.json"
    generation.write_text(json.dumps({"eos_token_id": 2}))

    def unavailable_download(*, repo_id, filename, revision):
        assert (repo_id, revision) == ("test/reference", "pinned-revision")
        if filename == missing:
            raise LocalEntryNotFoundError(f"Hub unavailable and {filename} is not cached")
        return str(generation)

    monkeypatch.setattr(hf_checkpoints, "hf_hub_download", unavailable_download)
    output = tmp_path / "output"
    output.mkdir()
    weights = output / SAFE_TENSORS_MODEL
    safetensors.numpy.save_file({"weight": np.ones(1)}, str(weights))
    original = weights.read_bytes()
    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(23))
        with pytest.raises(LocalEntryNotFoundError):
            converter.save_pretrained(model, str(output), save_reference_code=False)
    assert weights.read_bytes() == original


def test_parallel_export_matches_serial_bytes_and_host_budget(local_gpt2_tokenizer_path, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    config = Gpt2Config(
        hidden_dim=32, num_heads=2, num_layers=1, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    converter = replace(config.hf_checkpoint_converter(), reference_checkpoint=None)
    fs = fsspec.filesystem("memory")
    serial_path = f"memory://levanter/export-serial/{uuid.uuid4().hex}"
    parallel_path = f"memory://levanter/export-parallel/{uuid.uuid4().hex}"
    budget_path = f"memory://levanter/export-budget/{uuid.uuid4().hex}"

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(5))
        options = dict(max_shard_size=4096, save_tokenizer=False, save_reference_code=False)
        converter.save_pretrained(model, serial_path, max_concurrent_shards=1, **options)

        barrier = threading.Barrier(2)
        upload_count = 0
        upload_lock = threading.Lock()
        original_put = type(fs).put

        def concurrent_put(self, *args, **kwargs):
            nonlocal upload_count
            assert Path(args[0]).parent.parent == tmp_path
            with upload_lock:
                upload_count += 1
                this_upload = upload_count
            if this_upload <= 2:
                barrier.wait(timeout=30)
            return original_put(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(fs), "put", concurrent_put)
            converter.save_pretrained(model, parallel_path, max_concurrent_shards=4, **options)

        serial_files = {os.path.basename(name): fs.cat(name) for name in fs.find(serial_path)}
        parallel_files = {os.path.basename(name): fs.cat(name) for name in fs.find(parallel_path)}
        assert parallel_files == serial_files

        budgets = []

        def make_budget(limit_bytes):
            budget = HostByteBudget(limit_bytes)
            budgets.append(budget)
            return budget

        shard_payloads = [
            len(data) - 8 - int.from_bytes(data[:8], "little")
            for name, data in serial_files.items()
            if name.endswith(".safetensors")
        ]
        with monkeypatch.context() as patch:
            patch.setattr(hf_export, "HostByteBudget", make_budget)
            converter.save_pretrained(
                model, budget_path, export_host_budget_bytes=1, max_concurrent_shards=4, **options
            )

        budget_files = {os.path.basename(name): fs.cat(name) for name in fs.find(budget_path)}
        assert budget_files == serial_files
        assert budgets[0].peak_bytes == 2 * max(shard_payloads)
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("scheme", ["", "file://"])
def test_hf_export_preserves_scalar_and_singleton_shapes_without_scratch(tmp_path, monkeypatch, scheme):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "unavailable-scratch"))
    destination = tmp_path / "export"
    weights = {"scalar": jnp.asarray(0.5, dtype=jnp.bfloat16), "singleton": jnp.asarray([0.5], dtype=jnp.bfloat16)}
    with use_test_mesh():
        hf_export.save_hf_shards(
            {SAFE_TENSORS_MODEL: weights},
            lambda _keys: weights,
            scheme + str(destination),
            export_host_budget_bytes=8,
            max_concurrent_shards=1,
        )

    with safetensors.safe_open(destination / SAFE_TENSORS_MODEL, framework="np") as shard:
        for key, value in weights.items():
            exported = shard.get_tensor(key)
            assert exported.shape == value.shape
            assert exported.dtype == value.dtype
            assert exported.tobytes() == jax.device_get(value).tobytes()


def test_host_hf_export_matches_device_format_and_splits_experts(tmp_path):
    bank = np.arange(24, dtype=np.float32).reshape(4, 3, 2).astype(jnp.bfloat16).swapaxes(-1, -2)
    weights = {
        "bank": bank,
        "scalar": np.asarray(0.5, dtype=np.float32),
        "singleton": np.asarray([0.25], dtype=np.float32),
    }
    shards = {
        "model-00001-of-00002.safetensors": {
            name: jax.ShapeDtypeStruct(value.shape, value.dtype)
            for name, value in weights.items()
            if name != "singleton"
        },
        "model-00002-of-00002.safetensors": {"singleton": jax.ShapeDtypeStruct((1,), weights["singleton"].dtype)},
    }
    tensor_names = {
        "bank": tuple(f"expert.{i}.weight" for i in range(4)),
        "scalar": ("scalar",),
        "singleton": ("singleton",),
    }
    options = dict(export_host_budget_bytes=1024, max_concurrent_shards=2, tensor_names=tensor_names)
    host_root = tmp_path / "host"
    device_root = tmp_path / "device"
    hf_export.save_host_hf_shards(shards, lambda keys: {key: weights[key] for key in keys}, str(host_root), **options)
    with use_test_mesh():
        device_weights = {name: jnp.asarray(value) for name, value in weights.items()}
        hf_export.save_hf_shards(
            shards, lambda keys: {key: device_weights[key] for key in keys}, str(device_root), **options
        )
    for filename in shards:
        assert (host_root / filename).read_bytes() == (device_root / filename).read_bytes()
    tensors = safetensors.numpy.load_file(host_root / "model-00001-of-00002.safetensors")
    assert set(tensors) == {*(f"expert.{i}.weight" for i in range(4)), "scalar"}
    for expert in range(4):
        actual = tensors[f"expert.{expert}.weight"]
        assert actual.shape == (2, 3)
        assert actual.dtype == bank.dtype
        assert actual.tobytes() == bank[expert].tobytes()
    assert tensors["scalar"].shape == ()


def test_host_hf_export_resumes_after_input_failure_and_rejects_corruption(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    np.save(source / "first.npy", values)
    shards = {
        f"model-{number:05d}-of-00002.safetensors": {name: jax.ShapeDtypeStruct(values.shape, values.dtype)}
        for number, name in enumerate(("first", "second"), start=1)
    }
    destination = tmp_path / "export"
    options = dict(
        export_host_budget_bytes=4 * values.nbytes,
        max_concurrent_shards=2,
        resume=hf_export.HFShardResume(StoragePath(str(destination)), "host-resume-test"),
    )

    def load(keys):
        return {key: np.load(source / f"{key}.npy") for key in keys}

    with pytest.raises(FileNotFoundError):
        hf_export.save_host_hf_shards(shards, load, str(destination), **options)
    first = destination / "model-00001-of-00002.safetensors"
    completed_bytes = first.read_bytes()
    completed_mtime = first.stat().st_mtime_ns
    (source / "first.npy").unlink()
    np.save(source / "second.npy", values + 1)
    records = hf_export.save_host_hf_shards(shards, load, str(destination), **options)
    assert [record.filename for record in records] == list(shards)
    assert first.read_bytes() == completed_bytes and first.stat().st_mtime_ns == completed_mtime
    second = safetensors.numpy.load_file(destination / "model-00002-of-00002.safetensors")
    np.testing.assert_array_equal(second["second"], values + 1)
    damaged = completed_bytes[:-1] + bytes([completed_bytes[-1] ^ 1])
    first.write_bytes(damaged)
    with pytest.raises(ValueError, match="integrity"):
        hf_export.save_host_hf_shards(shards, load, str(destination), **options)
    assert first.read_bytes() == damaged


def _export_on_cpu_rank(coordinator, destination, expected):
    jax.distributed.initialize(
        coordinator_address=coordinator,
        num_processes=2,
        process_id=int(os.environ[IRIS_MULTIGPU_PROCESS_INDEX_ENV]),
        local_device_ids=[0],
    )
    mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=1)
    with jax.set_mesh(mesh):
        bank = jax.make_array_from_callback(
            expected.shape, NamedSharding(mesh, P("expert", None, None)), lambda index: expected[index]
        )
        weights = {"bank": bank}
        shards = {f"model-{i}.safetensors": weights for i in range(2)}
        options = dict(
            export_host_budget_bytes=1,
            max_concurrent_shards=2,
            tensor_names={"bank": tuple(f"expert.{i}" for i in range(4))},
        )
        with patch.object(hf_export, "save_file", side_effect=OSError("write interrupted")):
            with pytest.raises((OSError, RuntimeError)):
                hf_export.save_hf_shards(shards, lambda _keys: weights, destination, **options)
        multihost_utils.sync_global_devices("after-failed-export")
        hf_export.save_hf_shards(shards, lambda _keys: weights, destination, **options)
    jax.distributed.shutdown()


def test_hf_shard_writer_failure_keeps_two_cpu_ranks_matched(tmp_path):
    expected = np.arange(24, dtype=np.float32).reshape(4, 3, 2)
    port = allocate_tcp_port()
    entrypoint = Entrypoint.from_callable(_export_on_cpu_rank, f"127.0.0.1:{port}", str(tmp_path), expected)
    for name, contents in entrypoint.workdir_files.items():
        (tmp_path / name).write_bytes(contents)
    env = {
        key: value
        for key, value in os.environ.items()
        if key.lower() not in ("http_proxy", "https_proxy", "all_proxy")
    }
    env.update(
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=1",
        IRIS_PYTHON=sys.executable,
        IRIS_WORKDIR=str(tmp_path),
    )
    command = MultiGpuHook(nproc=2).wrap(entrypoint.command)
    with subprocess.Popen([sys.executable, *command[1:]], env=env, start_new_session=True) as process:
        try:
            assert process.wait(timeout=45) == 0
        finally:
            terminate_process_group(process)
    for shard in range(2):
        actual = safetensors.numpy.load_file(tmp_path / f"model-{shard}.safetensors")
        assert set(actual) == {f"expert.{i}" for i in range(4)}
        for i in range(4):
            assert actual[f"expert.{i}"].tobytes() == expected[i].tobytes()


# A simple wrapper to include diverse dtypes in a model
class BasicModelWrapper(ModuleWithStateDictSerialization, ModelWithHfSerializationMixin):
    model: Gpt2LMHeadModel
    an_int_param: jax.Array
    a_bool_buffer: jax.Array
    a_float_param: jax.Array

    @property
    def config(self):
        return self.model.config

    @property
    def Vocab(self):
        return self.model.Vocab

    @classmethod
    def init(cls, Vocab: Axis, config: Gpt2Config, *, key: PRNGKey) -> "BasicModelWrapper":
        model = Gpt2LMHeadModel.init(Vocab, config, key=key)
        an_int_param = jnp.array([-1, 0, 1, 2, 3], dtype=jnp.int32)
        a_bool_buffer = jnp.array([True, False, True, False], dtype=jnp.bool_)
        a_float_param = jnp.array([10.0, 20.0, 30.0], dtype=jnp.float32)

        return BasicModelWrapper(
            model=model,
            an_int_param=an_int_param,
            a_bool_buffer=a_bool_buffer,
            a_float_param=a_float_param,
        )

    def _state_dict_key_map(self):
        # This tells the serialization logic how to map attribute names to state dict keys
        # We want the wrapper's parameters to be at the top level.
        # The Gpt2LMHeadModel's parameters will be nested under "model" if we follow its own mapping.
        return {
            "model": "model",
            "an_int_param": "an_int_param",
            "a_bool_buffer": "a_bool_buffer",
            "a_float_param": "a_float_param",
        }


def test_save_pretrained_with_custom_dtype(local_gpt2_tokenizer_path):
    gpt2_config = Gpt2Config(num_layers=1, num_heads=1, hidden_dim=32, use_flash_attention=False)
    converter = gpt2_config.hf_checkpoint_converter(ref_checkpoint=local_gpt2_tokenizer_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        os.makedirs(tmpdir, exist_ok=True)

        with use_test_mesh():
            # Wrap the model
            wrapped_model = BasicModelWrapper.init(converter.Vocab, gpt2_config, key=PRNGKey(0))

            # Ensure initial dtypes are as expected
            assert wrapped_model.model.transformer.blocks.stacked.attn.c_attn.weight.array.dtype == jnp.float32
            assert wrapped_model.a_float_param.dtype == jnp.float32
            assert wrapped_model.an_int_param.dtype == jnp.int32
            assert wrapped_model.a_bool_buffer.dtype == jnp.bool_

            converter.save_pretrained(
                wrapped_model,
                tmpdir,
                save_tokenizer=False,
                save_reference_code=False,
                max_shard_size=int(10e9),
                dtype=jnp.bfloat16,
            )

        saved_file = os.path.join(tmpdir, SAFE_TENSORS_MODEL)
        assert os.path.exists(saved_file)

        tensors = safetensors.safe_open(saved_file, framework="jax", device="cpu")

        # Check dtypes in the saved file
        # Gpt_model float params should be bfloat16
        print(tensors.keys())
        assert tensors.get_tensor("model.wte.weight").dtype == jnp.bfloat16
        # Wrapper's own float param should be bfloat16
        assert tensors.get_tensor("a_float_param").dtype == jnp.bfloat16
        # Int and Bool params should remain unchanged
        assert tensors.get_tensor("an_int_param").dtype == jnp.int32
        assert tensors.get_tensor("a_bool_buffer").dtype == jnp.bool_

        # This part is tricky because load_pretrained is for LmWithHfSerializationMixin and expects a certain structure.
        # We saved a TestModelWrapper's state_dict.
        # For now, verifying the saved file's dtypes is the primary goal for this unit test.
        # A full load test would require TestModelWrapper to be an LmWithHfSerializationMixin, which is overkill.


def test_save_pretrained_default_dtype(local_gpt2_tokenizer_path):
    gpt2_config = Gpt2Config(num_layers=1, num_heads=1, hidden_dim=32, use_flash_attention=False)
    converter = gpt2_config.hf_checkpoint_converter(ref_checkpoint=local_gpt2_tokenizer_path)

    mp_policy = jmp.get_policy("float32")
    expected_float_dtype = mp_policy.param_dtype  # usually float32

    # Cast float params to expected_float_dtype to be sure
    def cast_floats(x):
        if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(expected_float_dtype)
        return x

    with tempfile.TemporaryDirectory() as tmpdir:
        with use_test_mesh():
            wrapped_model = BasicModelWrapper.init(converter.Vocab, gpt2_config, key=PRNGKey(0))
            wrapped_model = jax.tree_util.tree_map(cast_floats, wrapped_model, is_leaf=eqx.is_array)

            assert (
                wrapped_model.model.transformer.blocks.stacked.attn.c_attn.weight.array.dtype == expected_float_dtype
            )
            assert wrapped_model.a_float_param.dtype == expected_float_dtype
            assert wrapped_model.an_int_param.dtype == jnp.int32
            assert wrapped_model.a_bool_buffer.dtype == jnp.bool_

        # Save the wrapped_model without passing dtype
        # Similar to the above test, using _save_pretrained_local for direct testing.

        with use_test_mesh():
            converter.save_pretrained(
                wrapped_model,
                tmpdir,
                save_tokenizer=False,
                save_reference_code=False,
                max_shard_size=int(10e9),
            )  # No dtype override

        saved_file = os.path.join(tmpdir, SAFE_TENSORS_MODEL)
        assert os.path.exists(saved_file)

        tensors = safetensors.safe_open(saved_file, framework="jax", device="cpu")

        # Check dtypes in the saved file - all should be original
        assert tensors.get_tensor("model.wte.weight").dtype == expected_float_dtype
        assert tensors.get_tensor("a_float_param").dtype == expected_float_dtype
        assert tensors.get_tensor("an_int_param").dtype == jnp.int32
        assert tensors.get_tensor("a_bool_buffer").dtype == jnp.bool_


def test_save_pretrained_to_memory_fs(local_gpt2_tokenizer_path):
    fs = fsspec.filesystem("memory")
    path = f"memory://levanter/hf-save/{uuid.uuid4().hex}"

    gpt2_config = Gpt2Config(
        num_layers=4, num_heads=1, hidden_dim=32, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    converter = replace(gpt2_config.hf_checkpoint_converter(), reference_checkpoint=None)

    try:
        fs.rm(path, recursive=True)
    except FileNotFoundError:
        pass

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, gpt2_config, key=PRNGKey(4))

        converter.save_pretrained(
            model,
            path,
            max_shard_size=128,
            save_tokenizer=False,
            save_reference_code=False,
            save_feature_extractor=False,
        )

        stored_files = {fs._strip_protocol(file) for file in fs.find(path)}
        base_path = fs._strip_protocol(path)
        safetensor_files = {file for file in stored_files if file.endswith(".safetensors")}

        assert len(safetensor_files) > 1
        assert f"{base_path}/config.json" in stored_files
        assert f"{base_path}/{SAFE_TENSORS_INDEX_NAME}" in stored_files

        for file in safetensor_files:
            with fs.open(file, "rb") as fh:
                assert fh.read(1) != b""

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = os.path.join(tmpdir, "model")
        fs.get(f"{base_path}/", local_path, recursive=True)

        with use_test_mesh():
            reloaded_model = converter.load_pretrained(Gpt2LMHeadModel, ref=local_path, config=gpt2_config)

        original_state = to_torch_compatible_state_dict(model)
        reloaded_state = to_torch_compatible_state_dict(reloaded_model)
        assert original_state.keys() == reloaded_state.keys()
        for key, original_value in original_state.items():
            reloaded_value = reloaded_state[key]
            assert_trees_all_close(original_value, reloaded_value)

    fs.rm(base_path, recursive=True)


@pytest.mark.parametrize(
    ("explicit", "expected"),
    [
        (None, DERIVED_GENERATION_CONFIG),
        ({"eos_token_id": [2], "temperature": 0.3}, {**DERIVED_GENERATION_CONFIG, "temperature": 0.3}),
    ],
)
def test_save_pretrained_writes_complete_generation_config(local_gpt2_tokenizer_path, tmp_path, explicit, expected):
    gpt2_config = Gpt2Config(
        num_layers=1, num_heads=1, hidden_dim=8, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    converter = replace(
        gpt2_config.hf_checkpoint_converter(),
        tokenizer=llama3_style_chat_tokenizer(),
        reference_checkpoint=None,
    )

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, gpt2_config, key=PRNGKey(0))
        converter.save_pretrained(
            model,
            str(tmp_path),
            save_reference_code=False,
            generation_config=explicit,
            generation_config_defaults=SAMPLING_DEFAULTS,
        )

    assert json.loads((tmp_path / "generation_config.json").read_text()) == expected


def test_save_pretrained_without_tokenizer_requires_eos_token_id(local_gpt2_tokenizer_path, tmp_path):
    gpt2_config = Gpt2Config(
        num_layers=1, num_heads=1, hidden_dim=8, use_flash_attention=False, tokenizer=local_gpt2_tokenizer_path
    )
    converter = replace(
        gpt2_config.hf_checkpoint_converter(),
        tokenizer=None,
        reference_checkpoint=None,
    )

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(Axis("vocab", 64), gpt2_config, key=PRNGKey(0))
        # Explicit generation_config without eos_token_id fails instead of writing an incomplete export.
        with pytest.raises(ValueError, match="eos_token_id"):
            converter.save_pretrained(
                model,
                str(tmp_path / "missing-eos"),
                save_reference_code=False,
                save_tokenizer=False,
                generation_config={"temperature": 0.6},
            )

        # Model config without eos_token_id and no tokenizer/generation_config fails instead of omitting the file.
        converter_no_eos = converter.with_config_overrides({"eos_token_id": None})
        with pytest.raises(ValueError, match="generation_config.json"):
            converter_no_eos.save_pretrained(
                model,
                str(tmp_path / "no-config-eos"),
                save_reference_code=False,
                save_tokenizer=False,
            )

        # When model config carries eos_token_id, save_pretrained still writes generation_config.json.
        converter_with_eos = converter.with_config_overrides({"eos_token_id": 2, "bos_token_id": 1})
        out = tmp_path / "from-model-config"
        converter_with_eos.save_pretrained(model, str(out), save_reference_code=False, save_tokenizer=False)
        assert json.loads((out / "generation_config.json").read_text()) == {"bos_token_id": 1, "eos_token_id": [2]}


def test_causal_lm_architecture_name_is_torch_free():
    """The degrade path derives `architectures` from the model type without importing torch."""
    assert _causal_lm_architecture_name(HfGpt2Config) == "GPT2LMHeadModel"


def _simulate_hub_offline(monkeypatch):
    """Make ``AutoConfig.from_pretrained`` fail for Hub ids but still work for local directories,
    mirroring a real HF outage (local files remain readable)."""
    real = transformers.AutoConfig.from_pretrained

    def _offline(pretrained_model_name_or_path, *args, **kwargs):
        if os.path.isdir(str(pretrained_model_name_or_path)):
            return real(pretrained_model_name_or_path, *args, **kwargs)
        raise OSError("We couldn't connect to 'https://huggingface.co' to load the files")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _offline)


def test_gpt2_converter_uses_configured_tokenizer_without_hub(local_gpt2_tokenizer_path, monkeypatch):
    """A configured tokenizer lets the GPT2 converter build without any HF Hub access: the config
    class is known statically and the tokenizer is loaded from the local directory."""
    _simulate_hub_offline(monkeypatch)

    converter = Gpt2Config(
        hidden_dim=32, num_heads=2, num_layers=2, tokenizer=local_gpt2_tokenizer_path
    ).hf_checkpoint_converter()

    assert converter.HfConfigClass.__name__ == "GPT2Config"
    assert converter.tokenizer is not None  # loaded from the local directory, not the Hub


def test_build_hf_config_dict_degrades_when_reference_unreachable(local_gpt2_tokenizer_path, monkeypatch):
    """An HF outage must not block a checkpoint save: with a local tokenizer the config is still
    produced and `architectures` is derived from the model type rather than the reference."""
    _simulate_hub_offline(monkeypatch)

    config = Gpt2Config(hidden_dim=32, num_heads=2, num_layers=2, max_seq_len=64, tokenizer=local_gpt2_tokenizer_path)
    converter = config.hf_checkpoint_converter()

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(0))
        dict_config = converter._build_hf_config_dict(model)

    assert dict_config["model_type"] == "gpt2"
    assert dict_config["architectures"] == ["GPT2LMHeadModel"]


def test_save_pretrained_writes_transformers4_and_5_rope_keys(tmp_path, local_gpt2_tokenizer_path):
    rope_parameters = {
        "rope_type": "llama3",
        "rope_theta": 500000,
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }
    nano_config = Gpt2Config(hidden_dim=32, num_heads=2, num_layers=2, resid_pdrop=0.0, use_flash_attention=False)
    converter = nano_config.hf_checkpoint_converter(ref_checkpoint=local_gpt2_tokenizer_path).with_config_overrides(
        {"rope_parameters": rope_parameters}
    )

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, nano_config, key=PRNGKey(0))
        converter.save_pretrained(model, str(tmp_path), save_tokenizer=False)

    saved = json.loads((tmp_path / "config.json").read_text())

    assert saved["rope_parameters"] == rope_parameters
    assert saved["rope_theta"] == 500000
    assert saved["rope_scaling"] == {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }


@dataclass(frozen=True)
class TinyVisionConfig:
    width: int = 2

    def to_hf_config(self, config_overrides: dict | None = None) -> HfViTConfig:
        return HfViTConfig(**{"hidden_size": self.width, **(config_overrides or {})})

    @classmethod
    def from_hf_config(cls, config: HfViTConfig) -> Self:
        return cls(width=config.hidden_size)


class TinyVisionModel(ModuleWithStateDictSerialization, VisionModelWithHfSerializationMixin[TinyVisionConfig]):
    vision_config: TinyVisionConfig = eqx.field(static=True)
    weight: jax.Array
    position_buffer: jax.Array

    @classmethod
    def init(cls, config: TinyVisionConfig, *, key) -> Self:
        return cls(config, jax.random.normal(key, (config.width, 3)), jnp.arange(config.width, dtype=jnp.float32))

    @property
    def config(self) -> TinyVisionConfig:
        return self.vision_config

    def __call__(self, pixels):
        return self.weight @ pixels + self.position_buffer

    def from_state_dict(self, state_dict, prefix=None):
        return replace(self, weight=jnp.asarray(state_dict[with_prefix(prefix, "weight")]))

    def to_state_dict(self, prefix=None):
        # Position buffers are reconstructed by initialization, as in HF checkpoints.
        return {with_prefix(prefix, "weight"): self.weight}


@pytest.mark.parametrize("prefix", [None, "", "vision_model"])
def test_vision_converter_restores_weights_and_missing_buffers(tmp_path, prefix):
    config = TinyVisionConfig(width=2)
    reference_config = config.to_hf_config()
    reference_config.architectures = ["ReferenceVisionModel"]
    reference_config.auto_map = {"AutoModel": "modeling_reference.ReferenceVisionModel"}
    reference_config.save_pretrained(tmp_path)
    weights = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    safetensors.numpy.save_file({with_prefix(prefix or None, "weight"): weights}, str(tmp_path / SAFE_TENSORS_MODEL))
    converter = HfVisionCheckpointConverter(
        TinyVisionConfig,
        reference_checkpoint=str(tmp_path),
        HfConfigClass=HfViTConfig,
        config_overrides={"image_size": 32},
        ignore_prefix=prefix,
    )
    pixels = jnp.array([2, 3, 4], dtype=jnp.float32)
    expected = np.array([20, 48], dtype=np.float32)
    with use_test_mesh():
        loaded = converter.load_pretrained(TinyVisionModel)
        np.testing.assert_allclose(eqx.filter_jit(lambda model: model(pixels))(loaded), expected)
        exported = tmp_path / "exported"
        converter.save_pretrained(loaded, str(exported), save_reference_code=False)
        restored = converter.load_pretrained(TinyVisionModel, ref=str(exported))
        np.testing.assert_allclose(eqx.filter_jit(lambda model: model(pixels))(restored), expected)
    np.testing.assert_array_equal(safetensors.numpy.load_file(exported / SAFE_TENSORS_MODEL)["weight"], weights)
    exported_config = HfViTConfig.from_pretrained(exported)
    assert exported_config.image_size == 32
    assert exported_config.architectures == ["ReferenceVisionModel"]
    assert exported_config.auto_map == {"AutoModel": "modeling_reference.ReferenceVisionModel"}


def test_vision_converter_accepts_dynamic_config_class_name(tmp_path):
    (tmp_path / "configuration_test_vision.py").write_text(
        "from transformers import ViTConfig\n\nclass CustomVisionConfig(ViTConfig):\n    pass\n"
    )

    converter = HfVisionCheckpointConverter(
        TinyVisionConfig,
        reference_checkpoint=str(tmp_path),
        HfConfigClass="configuration_test_vision.CustomVisionConfig",
    )

    assert issubclass(converter.HfConfigClass, HfViTConfig)


def test_vision_converter_exports_image_processor(tmp_path):
    image_processor = transformers.ViTImageProcessorPil(size={"height": 48, "width": 48})
    converter = HfVisionCheckpointConverter(
        TinyVisionConfig, HfConfigClass=HfViTConfig, image_processor=image_processor
    )
    with use_test_mesh():
        model = TinyVisionModel.init(TinyVisionConfig(width=2), key=PRNGKey(0))
        converter.save_pretrained(model, str(tmp_path), save_reference_code=False)

    restored = transformers.ViTImageProcessorPil.from_pretrained(tmp_path, local_files_only=True)
    assert restored.size == {"height": 48, "width": 48}
    assert not (tmp_path / "tokenizer.json").exists()


@pytest.mark.multidevice
@pytest.mark.parametrize("resize", [False, True])
def test_lm_converter_preserves_or_resizes_checkpoint_vocabulary(tmp_path, resize):
    config = Gpt2Config(max_seq_len=8, hidden_dim=8, num_layers=1, num_heads=1, use_flash_attention=False)
    tokenizer = llama3_style_chat_tokenizer()
    tokenizer.add_tokens(["world"])
    converter = HfLmCheckpointConverter(Gpt2Config, HfConfigClass=HfGpt2Config, tokenizer=tokenizer)
    checkpoint_vocab = converter.Vocab.resize(converter.Vocab.size + 1)
    with use_test_devices(2) as devices, use_test_mesh(mesh=Mesh(np.array(devices), ("data",))) as mesh:
        original = Gpt2LMHeadModel.init(checkpoint_vocab, config, key=PRNGKey(7))
        converter.save_pretrained(original, str(tmp_path), save_reference_code=False)
        loaded = converter.load_pretrained(
            Gpt2LMHeadModel,
            ref=str(tmp_path),
            axis_mapping={"vocab": "data"} if resize else None,
            resize_vocab_to_match_tokenizer=resize,
        )
        expected_size = converter.Vocab.size if resize else checkpoint_vocab.size
        assert loaded.Vocab.size == expected_size
        actual_embeddings = loaded.embeddings.token_embeddings.weight.array
        if resize:
            assert actual_embeddings.sharding.is_equivalent_to(NamedSharding(mesh, P("data", None)), ndim=2)
        np.testing.assert_array_equal(
            actual_embeddings,
            original.embeddings.token_embeddings.weight.array[:expected_size],
        )


def test_lm_export_applies_config_overrides_after_tokenizer_metadata(tmp_path):
    config = Gpt2Config(max_seq_len=8, hidden_dim=8, num_layers=1, num_heads=1, use_flash_attention=False)
    tokenizer = llama3_style_chat_tokenizer()
    converter = HfLmCheckpointConverter(
        Gpt2Config, HfConfigClass=HfGpt2Config, tokenizer=tokenizer, config_overrides={"eos_token_id": 4}
    )

    with use_test_mesh():
        model = Gpt2LMHeadModel.init(converter.Vocab, config, key=PRNGKey(0))
        converter.save_pretrained(model, str(tmp_path), save_reference_code=False)

    saved = HfGpt2Config.from_pretrained(tmp_path)
    assert saved.eos_token_id == 4
    assert saved.bos_token_id == tokenizer.bos_token_id


def test_from_hf_loads_the_named_tokenizer_for_a_tokenizer_free_checkpoint(tmp_path, local_gpt2_tokenizer_path):
    """from_hf must accept an explicitly named tokenizer for exports without tokenizer files.

    Marin's LevanterBackend resolves the model class with from_hf before it loads the serving
    tokenizer, so a tokenizer-free export needs the named source at converter-construction time.
    Inferring from the checkpoint itself fails there: there are no tokenizer files to load.
    """
    weights = tmp_path / "export"
    weights.mkdir()
    (weights / "config.json").write_text(json.dumps({"model_type": "llama"}))

    converter = HfLmCheckpointConverter.from_hf(str(weights), tokenizer=str(local_gpt2_tokenizer_path))

    named_tokenizer = load_tokenizer(str(local_gpt2_tokenizer_path))
    assert converter.Vocab.size == len(named_tokenizer)
