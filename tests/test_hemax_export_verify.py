# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import stat
import struct
from pathlib import Path

import pytest
from levanter.layers.rotary import Llama3RotaryEmbeddingsConfig
from levanter.models.llama import LlamaConfig
from levanter.models.mixtral import MixtralConfig
from levanter.models.qwen import QwenConfig
from levanter.trainer import TrainerConfig
from marin.export.hemax_verify import (
    HemaxExportSpec,
    build_export_spec,
    resolve_hemax_binary,
    verify_hf_export_with_hemax,
)
from marin.export.levanter_checkpoint import ConvertCheckpointStepConfig, convert_checkpoint_to_hf


def _write_fake_hemax(script_path: Path, body: str) -> Path:
    script_path.write_text(f"#!/usr/bin/env python3\n{body}\n")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
    return script_path


def _write_f32_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    offset = 0
    header: dict[str, dict] = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def _write_valid_marin_hf_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "vocab_size": 8,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "rope_theta": 500000.0,
                "torch_dtype": "float32",
                "tie_word_embeddings": False,
                "bos_token_id": 0,
                "eos_token_id": [1, 2],
            }
        )
    )
    (directory / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [
                    {"id": 0, "content": "<|begin_of_text|>", "special": True},
                    {"id": 1, "content": "<|end_of_text|>", "special": True},
                    {"id": 2, "content": "<|eot_id|>", "special": True},
                ],
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "<|begin_of_text|>": 0,
                        "<|end_of_text|>": 1,
                        "<|eot_id|>": 2,
                        "hello": 3,
                        "world": 4,
                        "a": 5,
                        "b": 6,
                        "c": 7,
                    },
                    "unk_token": "a",
                },
                "pre_tokenizer": {"type": "WhitespaceSplit"},
            }
        )
    )
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ text }}<|eot_id|>"}))
    (directory / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 0, "eos_token_id": [1, 2], "do_sample": True, "temperature": 0.6, "top_p": 0.95})
    )
    (directory / "LICENSE").write_text("OpenMDW License 1.1\n")
    (directory / "README.md").write_text(
        "---\nlicense: openmdw-1.1\n---\n\n"
        "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
        "Use at your own risk in production settings.\n\n"
        "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
        "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
        "By using this Marin model, you agree to comply with all applicable law.\n"
    )
    _write_f32_safetensors(
        directory / "model.safetensors",
        {
            "model.embed_tokens.weight": ([8, 4], [0.25] * 32),
            "lm_head.weight": ([8, 4], [0.25] * 32),
        },
    )


def test_build_export_spec_translates_hf_compat_configs() -> None:
    llama_spec = build_export_spec(
        LlamaConfig(max_seq_len=2048, rope=Llama3RotaryEmbeddingsConfig()),
        vocab_size=128256,
        config_overrides={"max_position_embeddings": 4096, "architectures": ["LlamaForCausalLM"]},
        require_tokenizer=False,
        marin_upload=True,
    )
    assert llama_spec.model_type == "llama"
    assert llama_spec.architectures == ("LlamaForCausalLM",)
    assert llama_spec.max_position_embeddings == 4096
    assert llama_spec.rope_theta == 500000.0
    assert llama_spec.vocab_size == 128256
    assert llama_spec.require_tokenizer is False
    assert llama_spec.marin_upload is True

    qwen_spec = build_export_spec(
        QwenConfig(max_seq_len=4096, use_sliding_window=True, sliding_window=1024),
        expected_dtype="bfloat16",
    )
    assert qwen_spec.model_type == "qwen2"
    assert qwen_spec.sliding_window == 1024
    assert qwen_spec.expected_dtype == "bfloat16"

    mixtral_spec = build_export_spec(MixtralConfig(max_seq_len=4096, n_routed_experts=8, num_experts_per_tok=2))
    assert mixtral_spec.model_type == "mixtral"
    assert mixtral_spec.num_experts_per_tok == 2


def test_verify_hf_export_parses_cli_json_and_surfaces_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    ok_bin = _write_fake_hemax(
        tmp_path / "hemax_ok",
        """
import json, sys
print(json.dumps({
    "passed": True,
    "dir": sys.argv[2],
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 8,
    "hidden_size": 4,
    "max_position_embeddings": 128,
    "torch_dtype": "bfloat16",
    "shards": 2,
    "tensors": 42,
    "total_bytes": 4096,
    "errors": [],
    "warnings": ["minor note"],
}))
""",
    )
    monkeypatch.chdir(tmp_path)
    result = verify_hf_export_with_hemax(
        export_dir, spec=HemaxExportSpec(marin_upload=True), hemax_binary=f"./{ok_bin.name}"
    )
    assert result.passed is True
    assert result.shards == 2
    assert result.tensors == 42
    assert result.warnings == ("minor note",)

    fail_bin = _write_fake_hemax(
        tmp_path / "hemax_fail",
        """
import json, sys
print(json.dumps({
    "passed": False,
    "dir": sys.argv[2],
    "errors": ["config.json rope_theta (10000.0) != expected (500000.0)", "missing LICENSE"],
    "warnings": [],
}))
sys.exit(1)
""",
    )
    with pytest.raises(RuntimeError, match=r"rope_theta.*missing LICENSE"):
        verify_hf_export_with_hemax(export_dir, hemax_binary=fail_bin)

    bad_json_bin = _write_fake_hemax(tmp_path / "hemax_bad_json", 'print("not-json")')
    with pytest.raises(RuntimeError, match="invalid JSON"):
        verify_hf_export_with_hemax(export_dir, hemax_binary=bad_json_bin)

    array_json_bin = _write_fake_hemax(tmp_path / "hemax_array_json", 'print("[]")')
    with pytest.raises(RuntimeError, match="unexpected JSON root"):
        verify_hf_export_with_hemax(export_dir, hemax_binary=array_json_bin)

    bad_fields_bin = _write_fake_hemax(
        tmp_path / "hemax_bad_fields",
        'print(\'{"passed": true, "shards": "many"}\')',
    )
    with pytest.raises(RuntimeError, match="malformed fields"):
        verify_hf_export_with_hemax(export_dir, hemax_binary=bad_fields_bin)


def test_verify_hf_export_rejects_remote_uris_and_upload_race() -> None:
    with pytest.raises(ValueError, match="local export directory"):
        verify_hf_export_with_hemax("gs://example-bucket/exports/model")

    remote_cfg = ConvertCheckpointStepConfig(
        checkpoint_path="gs://example-bucket/checkpoints/step-1000",
        trainer=TrainerConfig(),
        model=LlamaConfig(max_seq_len=128),
        output_path="gs://example-bucket/exports/model",
        verify_with_hemax=True,
    )
    with pytest.raises(ValueError, match="local output_path"):
        convert_checkpoint_to_hf(remote_cfg)

    upload_cfg = ConvertCheckpointStepConfig(
        checkpoint_path="gs://example-bucket/checkpoints/step-1000",
        trainer=TrainerConfig(),
        model=LlamaConfig(max_seq_len=128),
        output_path="/tmp/local-export",
        upload_to_hf="example-org/test-model",
        verify_with_hemax=True,
    )
    with pytest.raises(ValueError, match="cannot be combined with upload_to_hf"):
        convert_checkpoint_to_hf(upload_cfg)


def test_verify_hf_export_with_real_hemax_binary_end_to_end(tmp_path: Path) -> None:
    try:
        binary = resolve_hemax_binary()
    except FileNotFoundError:
        pytest.skip("hemax binary not installed on PATH")

    export_dir = tmp_path / "marin_hf_export"
    _write_valid_marin_hf_dir(export_dir)
    spec = build_export_spec(
        LlamaConfig(max_seq_len=128, rope=Llama3RotaryEmbeddingsConfig()),
        vocab_size=8,
        config_overrides={"architectures": ["LlamaForCausalLM"]},
        expected_dtype="float32",
        marin_upload=True,
    )

    result = verify_hf_export_with_hemax(export_dir, spec=spec, hemax_binary=binary)
    assert result.passed is True
    assert result.shards == 1
    assert result.tensors == 2

    (export_dir / "LICENSE").unlink()
    with pytest.raises(RuntimeError):
        verify_hf_export_with_hemax(export_dir, spec=spec, hemax_binary=binary)
