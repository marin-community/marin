# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for offline GrugMoE MXFP8 checkpoint quantization."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from marin.export.mxfp8 import (
    E8M0_EXPONENT_BIAS,
    FP8_E4M3_MAX,
    MXFP8_BLOCK_SIZE,
    build_quantization_config,
    classify_tensor,
    dequantize_mxfp8,
    quantize_checkpoint,
    quantize_tensor_mxfp8,
)
from safetensors.torch import load_file, save_file


def _matches_compressed_tensors_ignore(module_name: str, ignore_rules: list[str]) -> bool:
    """Match a module name using compressed-tensors exact and ``re:`` prefix rules."""
    for rule in ignore_rules:
        if rule.startswith("re:"):
            if re.match(rule.removeprefix("re:"), module_name):
                return True
        elif module_name == rule:
            return True
    return False


def test_mxfp8_quantize_dequantize_round_trip_and_mse_scale_selection() -> None:
    torch.manual_seed(0)
    weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.02
    # Include an all-zero block to confirm no NaN/Inf from zero amax.
    weight[10, :MXFP8_BLOCK_SIZE] = 0.0

    q_weight, scales, _ = quantize_tensor_mxfp8(weight)

    assert q_weight.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.uint8
    assert scales.shape == (64, 128 // MXFP8_BLOCK_SIZE)

    dequant = dequantize_mxfp8(q_weight, scales)
    assert torch.isfinite(dequant).all()
    assert torch.equal(dequant[10, :MXFP8_BLOCK_SIZE], torch.zeros(MXFP8_BLOCK_SIZE, dtype=torch.bfloat16))
    rel_err = (weight.float() - dequant.float()).norm() / weight.float().norm()
    assert rel_err < 0.03

    # Construct a block whose amax barely exceeds FP8_E4M3_MAX (forcing ceil scale = 2.0, E8M0=128)
    # while the remaining 31 elements sit in the E4M3 subnormal range: MSE selection must choose
    # ceil - 1 (scale = 1.0, E8M0=127) and beat ceil-only squared error.
    boundary = torch.full((1, MXFP8_BLOCK_SIZE), 0.014, dtype=torch.float32)
    boundary[0, 0] = FP8_E4M3_MAX + 0.001
    ceil_exp = int(E8M0_EXPONENT_BIAS) + 1
    ceil_q = (boundary / 2.0).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    ceil_sq_err = float((boundary - ceil_q.to(torch.float32) * 2.0).square().sum().item())

    _, b_scales, b_stats = quantize_tensor_mxfp8(boundary)
    assert b_stats.num_lower_scale_blocks == 1
    assert int(b_scales.item()) == ceil_exp - 1
    assert b_stats.sq_err < ceil_sq_err


def test_mxfp8_e8m0_scale_encoding_matches_vllm_upcast() -> None:
    """Verify uint8 E8M0 scale bytes match IEEE-754 exponent upcast and vLLM's exp2(scale - 127)."""
    exponents = [-10, -4, -1, 0, 1, 5]
    weight = torch.zeros(len(exponents), MXFP8_BLOCK_SIZE, dtype=torch.float32)
    for row, exp in enumerate(exponents):
        # Exact representable power-of-two multiples of FP8_E4M3_MAX give zero error at E8M0 = 127 + exp.
        scale = 2.0**exp
        weight[row, 0] = FP8_E4M3_MAX * scale
        weight[row, 1] = -256.0 * scale
        weight[row, 2] = 16.0 * scale

    q_weight, scales, _ = quantize_tensor_mxfp8(weight)
    expected_codes = torch.tensor(
        [[int(E8M0_EXPONENT_BIAS) + exp] for exp in exponents],
        dtype=torch.uint8,
    )
    assert torch.equal(scales, expected_codes)

    # Independent IEEE-754 E8M0 -> FP32 bit-shift upcast must match vLLM's exp2(scale - 127).
    bitshift_descale = (scales.to(torch.int32) << 23).view(torch.float32)
    exp2_descale = torch.exp2(scales.to(torch.float32) - E8M0_EXPONENT_BIAS)
    assert torch.equal(bitshift_descale, exp2_descale)

    reconstructed = q_weight.to(torch.float32) * bitshift_descale
    assert torch.equal(reconstructed, weight)


def test_mxfp8_ignore_list_matches_kept_linear_tensors() -> None:
    """Every linear module kept in BF16/FP32 must match compressed-tensors ignore; quantized ones must not."""
    linear_weights = [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.mlp.router.weight",
        "model.layers.0.self_attn.attn_gate.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.3.mlp.latent_down_proj.weight",
        "model.layers.3.mlp.latent_up_proj.weight",
        "model.layers.12.shared_experts.1.gate_proj.weight",
        "model.layers.12.shared_experts.1.up_proj.weight",
        "model.layers.12.shared_experts.1.down_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.47.mlp.experts.383.up_proj.weight",
        "model.layers.47.mlp.experts.383.down_proj.weight",
        "model.embed_gated_norm.down_proj.weight",
        "model.final_gated_norm.up_proj.weight",
        "model.layers.0.attn_gated_norm.down_proj.weight",
        "model.layers.0.mlp_gated_norm.up_proj.weight",
    ]
    non_linear_weights = [
        "model.layers.0.mlp.router.bias",
        "model.layers.0.sconv_attn.weight",
        "model.layers.0.sconv_mlp.weight",
        "model.layers.0.self_attn.sconv_k.weight",
        "model.embed_norm.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.latent_norm.weight",
    ]

    ignore_rules = build_quantization_config()["ignore"]

    for tensor_name in linear_weights:
        should_quant, _ = classify_tensor(tensor_name)
        module_name = tensor_name.removesuffix(".weight")
        is_ignored = _matches_compressed_tensors_ignore(module_name, ignore_rules)
        assert (
            is_ignored != should_quant
        ), f"Mismatch for {tensor_name}: should_quant={should_quant}, ignored={is_ignored}"

    for tensor_name in non_linear_weights:
        should_quant, _ = classify_tensor(tensor_name)
        assert not should_quant

    with pytest.raises(ValueError, match="Unclassified tensor name"):
        classify_tensor("model.layers.0.unexpected_proj.weight")


def _write_synthetic_grug_checkpoint(src: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    src.mkdir(parents=True)
    torch.manual_seed(42)
    shard1 = {
        "model.embed_tokens.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.router.weight": torch.randn(8, 64, dtype=torch.float32),
        "model.layers.0.mlp.router.bias": torch.zeros(8, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.self_attn.attn_gate.weight": torch.randn(4, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.latent_down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    shard2 = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.shared_experts.0.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
    }
    save_file(shard1, str(src / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(src / "model-00002-of-00002.safetensors"))

    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )
    (src / "config.json").write_text(json.dumps({"model_type": "grug_moe", "architectures": ["GrugMoeForCausalLM"]}))
    (src / "generation_config.json").write_text(json.dumps({"do_sample": True}))
    return shard1, shard2


@pytest.mark.parametrize("num_workers", [1, 2], ids=["single_worker", "two_workers"])
def test_mxfp8_quantize_checkpoint_round_trip_and_deterministic_resume(tmp_path: Path, num_workers: int) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    shard1, shard2 = _write_synthetic_grug_checkpoint(src)

    manifest = quantize_checkpoint(str(src), str(dst), num_workers=num_workers)
    assert manifest["num_shards"] == 2
    assert manifest["partial"] is False
    assert (dst / "generation_config.json").exists()

    out_cfg = json.loads((dst / "config.json").read_text())
    assert out_cfg["quantization_config"] == build_quantization_config()

    out_idx = json.loads((dst / "model.safetensors.index.json").read_text())
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_scale" in out_idx["weight_map"]
    assert "model.layers.0.self_attn.q_proj.weight_scale" not in out_idx["weight_map"]
    assert "model.layers.0.mlp.latent_down_proj.weight_scale" not in out_idx["weight_map"]
    assert "model.layers.0.shared_experts.0.gate_proj.weight_scale" not in out_idx["weight_map"]
    assert "lm_head.weight_scale" not in out_idx["weight_map"]

    out_s1 = load_file(str(dst / "model-00001-of-00002.safetensors"))
    out_s2 = load_file(str(dst / "model-00002-of-00002.safetensors"))
    # Dense linear weights stay bit-identical BF16.
    assert torch.equal(
        out_s1["model.layers.0.self_attn.q_proj.weight"], shard1["model.layers.0.self_attn.q_proj.weight"]
    )
    assert torch.equal(
        out_s2["model.layers.0.shared_experts.0.gate_proj.weight"],
        shard2["model.layers.0.shared_experts.0.gate_proj.weight"],
    )
    # Routed experts are MXFP8 and dequantize accurately back to BF16.
    q_gate = out_s2["model.layers.0.mlp.experts.0.gate_proj.weight"]
    s_gate = out_s2["model.layers.0.mlp.experts.0.gate_proj.weight_scale"]
    assert q_gate.dtype == torch.float8_e4m3fn
    assert s_gate.dtype == torch.uint8
    assert s_gate.shape == (64, 64 // MXFP8_BLOCK_SIZE)
    dq_gate = dequantize_mxfp8(q_gate, s_gate)
    orig_gate = shard2["model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert (orig_gate.float() - dq_gate.float()).norm() / orig_gate.float().norm() < 0.03

    # Re-running on a finished export must produce bit-identical manifest bytes so checkpoint digests stay stable.
    manifest_path = dst / "mxfp8_quant_manifest.json"
    first_manifest_bytes = manifest_path.read_bytes()
    resumed = quantize_checkpoint(str(src), str(dst), num_workers=num_workers)
    assert resumed == manifest
    assert manifest_path.read_bytes() == first_manifest_bytes


def test_mxfp8_quantize_checkpoint_rejects_same_source_and_destination(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    _write_synthetic_grug_checkpoint(src)
    shard1_path = src / "model-00001-of-00002.safetensors"
    original_bytes = shard1_path.read_bytes()

    with pytest.raises(ValueError, match="must differ"):
        quantize_checkpoint(str(src), str(src / "."), num_workers=1)

    assert shard1_path.read_bytes() == original_bytes


def test_mxfp8_resume_invalidates_cache_on_source_or_destination_change(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    _, shard2 = _write_synthetic_grug_checkpoint(src)

    first = quantize_checkpoint(str(src), str(dst), num_workers=1)
    dst_shard2 = dst / "model-00002-of-00002.safetensors"
    original_bytes = dst_shard2.read_bytes()

    # Corrupting the destination shard while preserving its exact byte length must force re-quantization.
    corrupted = bytearray(original_bytes)
    corrupted[-1] ^= 0xFF
    dst_shard2.write_bytes(bytes(corrupted))
    repaired = quantize_checkpoint(str(src), str(dst), num_workers=1)
    assert dst_shard2.read_bytes() == original_bytes
    assert repaired["shards"] == first["shards"]

    # Updating the source shard with different weights of the same shape/size must invalidate the cache.
    updated_shard2 = dict(shard2)
    updated_shard2["model.layers.0.mlp.experts.0.gate_proj.weight"] = -shard2[
        "model.layers.0.mlp.experts.0.gate_proj.weight"
    ]
    save_file(updated_shard2, str(src / "model-00002-of-00002.safetensors"))
    refreshed = quantize_checkpoint(str(src), str(dst), num_workers=1)
    assert refreshed["shards"][1]["sha256"] != first["shards"][1]["sha256"]
    reloaded = load_file(str(dst_shard2))
    dq_new = dequantize_mxfp8(
        reloaded["model.layers.0.mlp.experts.0.gate_proj.weight"],
        reloaded["model.layers.0.mlp.experts.0.gate_proj.weight_scale"],
    )
    orig_new = updated_shard2["model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert (orig_new.float() - dq_new.float()).norm() / orig_new.float().norm() < 0.03


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")], ids=["nan", "pos_inf", "neg_inf"])
def test_mxfp8_quantize_tensor_rejects_non_finite_weights(bad_value: float) -> None:
    weight = torch.zeros(4, MXFP8_BLOCK_SIZE, dtype=torch.bfloat16)
    weight[1, 3] = bad_value
    with pytest.raises(ValueError, match="non-finite"):
        quantize_tensor_mxfp8(weight)


def test_mxfp8_quantize_checkpoint_rejects_missing_index_weights(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    _write_synthetic_grug_checkpoint(src)

    index_path = src / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["model.layers.0.mlp.experts.99.gate_proj.weight"] = "model-00002-of-00002.safetensors"
    index_path.write_text(json.dumps(index))

    with pytest.raises(ValueError, match="missing 2 weight"):
        quantize_checkpoint(str(src), str(dst), num_workers=1)

    assert not (dst / "config.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()


def test_mxfp8_quantize_checkpoint_max_shards_omits_final_metadata(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    _write_synthetic_grug_checkpoint(src)

    manifest = quantize_checkpoint(str(src), str(dst), num_workers=1, max_shards=1)

    assert manifest["partial"] is True
    assert manifest["num_shards"] == 1
    assert manifest["total_source_shards"] == 2
    assert (dst / "model-00001-of-00002.safetensors").exists()
    assert not (dst / "config.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()


def test_mxfp8_worker_sigkill_raises_instead_of_hanging(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    _write_synthetic_grug_checkpoint(src)

    # Inject a sitecustomize hook that SIGKILLs spawned worker processes when they load a shard,
    # reproducing an OOM/SIGKILL without touching production code or polling.
    inject_dir = tmp_path / "inject"
    inject_dir.mkdir()
    (inject_dir / "sitecustomize.py").write_text(
        "import os, signal, sys\n"
        "if any('spawn_main' in arg for arg in sys.orig_argv):\n"
        "    import safetensors.torch\n"
        "    def _sigkill_worker(*args, **kwargs):\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    safetensors.torch.load_file = _sigkill_worker\n"
    )
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{inject_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(inject_dir)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "marin.export.mxfp8",
            "--src",
            str(src),
            "--dst",
            str(dst),
            "--num-workers",
            "2",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "BrokenProcessPool" in result.stderr, result.stderr
