#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline streaming GPU MXFP8 quantizer for GrugMoE (Mochi) checkpoints.

Reads a BF16 safetensors checkpoint from object storage or local disk, quantizes
eligible weights to OCP MXFP8 (``float8_e4m3fn`` values with ``uint8`` E8M0
per-32-element scales along the input dimension) in ``compressed-tensors``
format, and writes the quantized checkpoint to the destination path.

Defaults to ``QuantizationScope.EXPERTS_ONLY``, which quantizes routed MoE
experts (97.6% of Mochi 535B parameters) and keeps embeddings, ``lm_head``,
router, attention, latent projections, shared experts, and norms in BF16/FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from rigging.filesystem.transfer import copy as copy_storage_file
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8
MXFP8_BLOCK_SIZE = 32
FP8_E4M3_MAX = float(torch.finfo(MXFP8_VALUE_DTYPE).max)  # 448.0
FP32_TINY = float(torch.finfo(torch.float32).tiny)
E8M0_EXPONENT_BIAS = 127.0
E8M0_MAX_FINITE_CODE = 254.0
_HASH_CHUNK_BYTES = 16 * 1024 * 1024
_ZERO_DIVISION_FLOOR = 1e-30
_CONTENT_TAG_KEYS = ("ETag", "etag", "md5Hash", "crc32c", "generation", "VersionId")


class ScaleMode(StrEnum):
    """Per-block E8M0 scale selection rule."""

    MSE = "mse"
    CEIL = "ceil"


class QuantizationScope(StrEnum):
    """Which GrugMoE linear weight families to quantize to MXFP8."""

    EXPERTS_ONLY = "experts_only"
    ALL_LINEAR = "all_linear"


_ROUTED_EXPERT_PATTERN = (
    "routed_expert",
    re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$"),
)

_DENSE_LINEAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("self_attn", re.compile(r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$")),
    ("latent_proj", re.compile(r"^model\.layers\.\d+\.mlp\.(latent_down_proj|latent_up_proj)\.weight$")),
    ("shared_expert", re.compile(r"^model\.layers\.\d+\.shared_experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$")),
)

_ALWAYS_KEEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^model\.embed_tokens\.weight$"),
    re.compile(r"^lm_head\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.router\.(weight|bias)$"),
    re.compile(r"^model\.layers\.\d+\.self_attn\.attn_gate\.weight$"),
    re.compile(r"^model\.(embed_gated_norm|final_gated_norm)\.(down_proj|up_proj)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.(attn_gated_norm|mlp_gated_norm)\.(down_proj|up_proj)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.(sconv_attn|sconv_mlp)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.self_attn\.sconv_k\.weight$"),
    re.compile(r"^model\.(embed_norm|norm)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight$"),
    re.compile(r"^model\.layers\.\d+\.mlp\.latent_norm\.weight$"),
)

_BASE_COMPRESSED_TENSORS_IGNORE: tuple[str, ...] = (
    "lm_head",
    "model.embed_tokens",
    "re:.*router$",
    r"re:.*gated_norm\..*",
    "re:.*attn_gate$",
)

_DENSE_COMPRESSED_TENSORS_IGNORE: tuple[str, ...] = (
    r"re:.*self_attn\..*",
    "re:.*latent_down_proj$",
    "re:.*latent_up_proj$",
    r"re:.*shared_experts\..*",
)


@dataclass(frozen=True)
class QuantizationStats:
    """Error and scale-selection statistics for one tensor or an aggregated family."""

    sq_err: float
    sq_norm: float
    max_abs_err: float
    num_elements: int
    num_lower_scale_blocks: int
    num_blocks: int
    num_tensors: int = 1

    def merge(self, other: QuantizationStats) -> QuantizationStats:
        return QuantizationStats(
            sq_err=self.sq_err + other.sq_err,
            sq_norm=self.sq_norm + other.sq_norm,
            max_abs_err=max(self.max_abs_err, other.max_abs_err),
            num_elements=self.num_elements + other.num_elements,
            num_lower_scale_blocks=self.num_lower_scale_blocks + other.num_lower_scale_blocks,
            num_blocks=self.num_blocks + other.num_blocks,
            num_tensors=self.num_tensors + other.num_tensors,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "sq_err": self.sq_err,
            "sq_norm": self.sq_norm,
            "max_abs_err": self.max_abs_err,
            "num_elements": self.num_elements,
            "num_lower_scale_blocks": self.num_lower_scale_blocks,
            "num_blocks": self.num_blocks,
            "num_tensors": self.num_tensors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizationStats:
        return cls(
            sq_err=float(data["sq_err"]),
            sq_norm=float(data["sq_norm"]),
            max_abs_err=float(data["max_abs_err"]),
            num_elements=int(data["num_elements"]),
            num_lower_scale_blocks=int(data["num_lower_scale_blocks"]),
            num_blocks=int(data["num_blocks"]),
            num_tensors=int(data["num_tensors"]),
        )


@dataclass(frozen=True)
class ShardResult:
    """Metadata and quantization metrics recorded for one processed safetensors shard."""

    shard_name: str
    src_url: str
    src_fingerprint: str
    dst_fingerprint: str
    scope: QuantizationScope
    scale_mode: ScaleMode
    src_file_bytes: int
    dst_file_bytes: int
    tensor_bytes_total: int
    sha256: str
    weight_keys: tuple[str, ...]
    quantized_count: int
    kept_count: int
    family_stats: dict[str, QuantizationStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_name": self.shard_name,
            "src_url": self.src_url,
            "src_fingerprint": self.src_fingerprint,
            "dst_fingerprint": self.dst_fingerprint,
            "scope": self.scope.value,
            "scale_mode": self.scale_mode.value,
            "src_file_bytes": self.src_file_bytes,
            "dst_file_bytes": self.dst_file_bytes,
            "tensor_bytes_total": self.tensor_bytes_total,
            "sha256": self.sha256,
            "weight_keys": list(self.weight_keys),
            "quantized_count": self.quantized_count,
            "kept_count": self.kept_count,
            "family_stats": {fam: st.to_dict() for fam, st in self.family_stats.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardResult:
        return cls(
            shard_name=str(data["shard_name"]),
            src_url=str(data.get("src_url", "")),
            src_fingerprint=str(data.get("src_fingerprint", "")),
            dst_fingerprint=str(data.get("dst_fingerprint", "")),
            scope=QuantizationScope(data["scope"]),
            scale_mode=ScaleMode(data["scale_mode"]),
            src_file_bytes=int(data["src_file_bytes"]),
            dst_file_bytes=int(data["dst_file_bytes"]),
            tensor_bytes_total=int(data["tensor_bytes_total"]),
            sha256=str(data["sha256"]),
            weight_keys=tuple(data["weight_keys"]),
            quantized_count=int(data["quantized_count"]),
            kept_count=int(data["kept_count"]),
            family_stats={fam: QuantizationStats.from_dict(st) for fam, st in data["family_stats"].items()},
        )


def classify_tensor(name: str, scope: QuantizationScope = QuantizationScope.EXPERTS_ONLY) -> tuple[bool, str]:
    """Return ``(should_quantize, family_name)`` for a GrugMoE tensor name.

    Fails fast on unrecognized tensor names so silent mis-quantization cannot occur.
    """
    routed_family, routed_pattern = _ROUTED_EXPERT_PATTERN
    if routed_pattern.match(name):
        return True, routed_family

    for family, pattern in _DENSE_LINEAR_PATTERNS:
        if pattern.match(name):
            if scope is QuantizationScope.ALL_LINEAR:
                return True, family
            return False, "kept_bf16_or_fp32"

    for pattern in _ALWAYS_KEEP_PATTERNS:
        if pattern.match(name):
            return False, "kept_bf16_or_fp32"

    raise ValueError(f"Unclassified tensor name in checkpoint: {name!r}")


def build_quantization_config(scope: QuantizationScope = QuantizationScope.EXPERTS_ONLY) -> dict[str, Any]:
    """Build the vLLM ``compressed-tensors`` MXFP8 ``quantization_config`` dictionary."""
    ignore = list(_BASE_COMPRESSED_TENSORS_IGNORE)
    if scope is QuantizationScope.EXPERTS_ONLY:
        ignore.extend(_DENSE_COMPRESSED_TENSORS_IGNORE)

    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": MXFP8_BLOCK_SIZE,
                    "dynamic": False,
                    "scale_dtype": "torch.uint8",
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": MXFP8_BLOCK_SIZE,
                    "dynamic": True,
                    "scale_dtype": "torch.uint8",
                },
            }
        },
        "ignore": ignore,
    }


@torch.no_grad()
def quantize_tensor_mxfp8(
    weight: torch.Tensor,
    scale_mode: ScaleMode = ScaleMode.MSE,
) -> tuple[torch.Tensor, torch.Tensor, QuantizationStats]:
    """Quantize a 2D weight tensor ``[M, K]`` to OCP MXFP8 (E4M3, block 32, E8M0 uint8).

    Returns:
        q_weight: ``[M, K]`` ``float8_e4m3fn``
        scales: ``[M, K // 32]`` ``uint8`` E8M0 scales biased by 127 (row-major unswizzled)
        stats: error and scale-selection statistics for the tensor
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    m, k = weight.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"Input dim K={k} must be divisible by {MXFP8_BLOCK_SIZE}")
    if not torch.isfinite(weight).all():
        raise ValueError("Weight tensor contains non-finite values (NaN or Inf)")

    num_blocks = k // MXFP8_BLOCK_SIZE
    x_fp32 = weight.to(torch.float32)
    x_blocked = x_fp32.view(m, num_blocks, MXFP8_BLOCK_SIZE)

    amax = x_blocked.abs().amax(dim=-1).clamp(min=FP32_TINY)
    scale_exp_ceil = (torch.ceil(torch.log2(amax / FP8_E4M3_MAX)) + E8M0_EXPONENT_BIAS).clamp(0.0, E8M0_MAX_FINITE_CODE)

    def _quantize_with_exponent(scale_exp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rescale = torch.exp2(E8M0_EXPONENT_BIAS - scale_exp).unsqueeze(-1)
        descale = torch.exp2(scale_exp - E8M0_EXPONENT_BIAS).unsqueeze(-1)
        q = (x_blocked * rescale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(MXFP8_VALUE_DTYPE)
        dq = q.to(torch.float32) * descale
        return q, dq

    q_ceil, dq_ceil = _quantize_with_exponent(scale_exp_ceil)

    if scale_mode is ScaleMode.CEIL:
        q_best, dq_best, scale_exp_best = q_ceil, dq_ceil, scale_exp_ceil
        num_lower = 0
    elif scale_mode is ScaleMode.MSE:
        scale_exp_low = (scale_exp_ceil - 1.0).clamp(0.0, E8M0_MAX_FINITE_CODE)
        q_low, dq_low = _quantize_with_exponent(scale_exp_low)
        err_ceil = (x_blocked - dq_ceil).square().sum(dim=-1)
        err_low = (x_blocked - dq_low).square().sum(dim=-1)
        use_low = err_low < err_ceil
        num_lower = int(use_low.sum().item())
        scale_exp_best = torch.where(use_low, scale_exp_low, scale_exp_ceil)
        q_best = torch.where(use_low.unsqueeze(-1), q_low, q_ceil)
        dq_best = torch.where(use_low.unsqueeze(-1), dq_low, dq_ceil)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    diff = x_blocked - dq_best
    sq_err = float(diff.square().sum(dtype=torch.float64).item())
    sq_norm = float(x_blocked.square().sum(dtype=torch.float64).item())
    max_abs_err = float(diff.abs().amax().item())

    q_weight = q_best.view(m, k).contiguous()
    scales = scale_exp_best.to(MXFP8_SCALE_DTYPE).view(m, num_blocks).contiguous()
    stats = QuantizationStats(
        sq_err=sq_err,
        sq_norm=sq_norm,
        max_abs_err=max_abs_err,
        num_elements=int(m * k),
        num_lower_scale_blocks=num_lower,
        num_blocks=int(m * num_blocks),
    )
    return q_weight, scales, stats


def dequantize_mxfp8(q_weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 weights to BF16 using vLLM's ``dequant_mxfp8_to_bf16`` math."""
    x_float = q_weight.to(torch.float32)
    num_blocks = q_weight.shape[-1] // MXFP8_BLOCK_SIZE
    x_blocked = x_float.view(*q_weight.shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)
    descale = torch.exp2(scales.to(torch.float32) - E8M0_EXPONENT_BIAS)
    return (x_blocked * descale.unsqueeze(-1)).view(*q_weight.shape).to(torch.bfloat16)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _sha256_url(url: str) -> str:
    fs, path = filesystem_for(url)
    h = hashlib.sha256()
    with fs.open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _object_fingerprint(url: str) -> str | None:
    """Return a content fingerprint for ``url``, or ``None`` if it does not exist.

    Uses server-side content tags (ETag/generation/checksum) on object stores to avoid
    downloading multi-gigabyte shards during resume checks, and falls back to SHA-256
    over the file bytes on local filesystems.
    """
    fs, path = filesystem_for(url)
    if not fs.exists(path):
        return None
    info = fs.info(path)
    tags = [(key, info[key]) for key in _CONTENT_TAG_KEYS if info.get(key) not in (None, "")]
    if tags:
        size = int(info.get("size", -1))
        encoded_tags = ",".join(f"{key}={value}" for key, value in tags)
        return f"meta:size={size},{encoded_tags}"
    return f"sha256:{_sha256_url(url)}"


def _url_exists(url: str) -> bool:
    fs, path = filesystem_for(url)
    return bool(fs.exists(path))


def _read_json(url: str) -> dict[str, Any]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _write_json(url: str, payload: dict[str, Any]) -> None:
    fs, path = filesystem_for(url)
    with fs.open(path, "wb") as f:
        f.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def process_shard(
    shard_name: str,
    src_dir: str,
    dst_dir: str,
    device: torch.device,
    scale_mode: ScaleMode,
    scope: QuantizationScope,
    tmp_dir: Path,
) -> ShardResult:
    """Download, quantize on ``device``, upload, and return shard metadata and stats."""
    stats_url = prefix_join(dst_dir, f"_quant_stats/{shard_name}.json")
    src_shard_url = prefix_join(src_dir, shard_name)
    dst_shard_url = prefix_join(dst_dir, shard_name)
    src_fingerprint = _object_fingerprint(src_shard_url)
    if src_fingerprint is None:
        raise FileNotFoundError(f"Source shard not found: {src_shard_url}")

    if _url_exists(stats_url):
        cached = ShardResult.from_dict(_read_json(stats_url))
        dst_fingerprint = _object_fingerprint(dst_shard_url)
        if (
            cached.src_url == src_shard_url
            and cached.src_fingerprint == src_fingerprint
            and cached.dst_fingerprint != ""
            and cached.dst_fingerprint == dst_fingerprint
            and cached.scope is scope
            and cached.scale_mode is scale_mode
        ):
            logger.info("Skipping already completed shard %s", shard_name)
            return cached

    t0 = time.monotonic()
    local_in = tmp_dir / f"in_{shard_name}"
    local_out = tmp_dir / f"out_{shard_name}"
    try:
        copy_storage_file(src_shard_url, str(local_in))
        t_dl = time.monotonic() - t0
        src_file_bytes = local_in.stat().st_size

        tensors = load_file(str(local_in), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        family_stats: dict[str, QuantizationStats] = {}
        tensor_bytes_total = 0
        quantized_count = 0
        kept_count = 0

        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite values (NaN or Inf) in tensor {name!r} of shard {shard_name!r}")
            should_quant, family = classify_tensor(name, scope=scope)
            if should_quant:
                gpu_t = tensor.to(device=device, non_blocking=True)
                q_w, scales, stats = quantize_tensor_mxfp8(gpu_t, scale_mode=scale_mode)
                q_w_cpu = q_w.to("cpu")
                scales_cpu = scales.to("cpu")
                scale_name = name[: -len(".weight")] + ".weight_scale"
                out_tensors[name] = q_w_cpu
                out_tensors[scale_name] = scales_cpu
                tensor_bytes_total += q_w_cpu.numel() * q_w_cpu.element_size()
                tensor_bytes_total += scales_cpu.numel() * scales_cpu.element_size()
                quantized_count += 1
                existing = family_stats.get(family)
                family_stats[family] = stats if existing is None else existing.merge(stats)
            else:
                out_tensors[name] = tensor
                tensor_bytes_total += tensor.numel() * tensor.element_size()
                kept_count += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_quant = time.monotonic() - t0 - t_dl

        save_file(out_tensors, str(local_out), metadata={"format": "pt"})
        dst_file_bytes = local_out.stat().st_size
        sha256 = _sha256_file(local_out)
        copy_storage_file(str(local_out), dst_shard_url)
        dst_fingerprint = _object_fingerprint(dst_shard_url)
        if dst_fingerprint is None:
            raise RuntimeError(f"Uploaded destination shard missing: {dst_shard_url}")
        t_total = time.monotonic() - t0

        result = ShardResult(
            shard_name=shard_name,
            src_url=src_shard_url,
            src_fingerprint=src_fingerprint,
            dst_fingerprint=dst_fingerprint,
            scope=scope,
            scale_mode=scale_mode,
            src_file_bytes=src_file_bytes,
            dst_file_bytes=dst_file_bytes,
            tensor_bytes_total=tensor_bytes_total,
            sha256=sha256,
            weight_keys=tuple(sorted(out_tensors.keys())),
            quantized_count=quantized_count,
            kept_count=kept_count,
            family_stats=family_stats,
        )
        _write_json(stats_url, result.to_dict())
        logger.info(
            "Shard %s done in %.1fs (dl=%.1fs quant=%.1fs): %.2f GB -> %.2f GB (%d quant, %d kept)",
            shard_name,
            t_total,
            t_dl,
            t_quant,
            src_file_bytes / 1e9,
            dst_file_bytes / 1e9,
            quantized_count,
            kept_count,
        )
        return result
    finally:
        for p in (local_in, local_out):
            if p.exists():
                p.unlink()


def _run_worker_bucket(
    worker_idx: int,
    shards: list[str],
    src_dir: str,
    dst_dir: str,
    scale_mode: ScaleMode,
    scope: QuantizationScope,
    use_cuda: bool,
) -> list[ShardResult]:
    device = torch.device(f"cuda:{worker_idx}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    with tempfile.TemporaryDirectory(prefix=f"mxfp8_w{worker_idx}_") as tmp:
        tmp_dir = Path(tmp)
        return [process_shard(shard_name, src_dir, dst_dir, device, scale_mode, scope, tmp_dir) for shard_name in shards]


def _run_shard_workers(
    all_shards: list[str],
    src_dir: str,
    dst_dir: str,
    *,
    scope: QuantizationScope,
    scale_mode: ScaleMode,
    num_workers: int,
    use_cuda: bool,
) -> list[ShardResult]:
    if num_workers == 1:
        return _run_worker_bucket(0, all_shards, src_dir, dst_dir, scale_mode, scope, use_cuda)

    ctx = mp.get_context("spawn")
    buckets: list[list[str]] = [[] for _ in range(num_workers)]
    for i, shard_name in enumerate(all_shards):
        buckets[i % num_workers].append(shard_name)

    shard_results: list[ShardResult] = []
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = [
            executor.submit(
                _run_worker_bucket,
                worker_idx,
                buckets[worker_idx],
                src_dir,
                dst_dir,
                scale_mode,
                scope,
                use_cuda,
            )
            for worker_idx in range(num_workers)
        ]
        for future in as_completed(futures):
            shard_results.extend(future.result())
    return shard_results


def _summarize_families(shard_results: list[ShardResult]) -> dict[str, dict[str, float | int]]:
    agg_families: dict[str, QuantizationStats] = {}
    for result in shard_results:
        for family, stats in result.family_stats.items():
            existing = agg_families.get(family)
            agg_families[family] = stats if existing is None else existing.merge(stats)

    summary: dict[str, dict[str, float | int]] = {}
    for family, agg in sorted(agg_families.items()):
        sq_norm = max(agg.sq_norm, _ZERO_DIVISION_FLOOR)
        sq_err = max(agg.sq_err, _ZERO_DIVISION_FLOOR)
        summary[family] = {
            "num_tensors": agg.num_tensors,
            "num_elements": agg.num_elements,
            "rmse": math.sqrt(agg.sq_err / max(agg.num_elements, 1)),
            "rel_l2_error": math.sqrt(agg.sq_err / sq_norm),
            "snr_db": 10.0 * math.log10(sq_norm / sq_err),
            "max_abs_err": agg.max_abs_err,
            "lower_scale_block_frac": agg.num_lower_scale_blocks / max(agg.num_blocks, 1),
        }
    return summary


def _copy_auxiliary_files(src_dir: str, dst_dir: str) -> list[str]:
    src_fs, src_path = filesystem_for(src_dir)
    skip_names = {"config.json", "model.safetensors.index.json"}
    copied: list[str] = []
    for entry in src_fs.ls(src_path, detail=True):
        if entry.get("type") == "directory":
            continue
        name = entry["name"].rstrip("/").rsplit("/", 1)[-1]
        if name in skip_names or name.endswith(".safetensors") or name.startswith("."):
            continue
        copy_storage_file(prefix_join(src_dir, name), prefix_join(dst_dir, name))
        copied.append(name)
    return sorted(copied)


def _validate_output_weight_map(
    src_weight_map: dict[str, str],
    selected_shards: set[str],
    output_weight_map: dict[str, str],
    scope: QuantizationScope,
) -> None:
    expected_weight_map: dict[str, str] = {}
    for key, shard_name in src_weight_map.items():
        if shard_name not in selected_shards:
            continue
        should_quant, _ = classify_tensor(key, scope=scope)
        expected_weight_map[key] = shard_name
        if should_quant:
            scale_key = key[: -len(".weight")] + ".weight_scale"
            expected_weight_map[scale_key] = shard_name

    missing = sorted(set(expected_weight_map) - set(output_weight_map))
    if missing:
        raise ValueError(f"Output checkpoint is missing {len(missing)} weight(s) from source index: {missing[:5]}")
    extra = sorted(set(output_weight_map) - set(expected_weight_map))
    if extra:
        raise ValueError(f"Output checkpoint has {len(extra)} unexpected weight(s) not in source index: {extra[:5]}")
    mismatched = [k for k, shard in expected_weight_map.items() if output_weight_map[k] != shard]
    if mismatched:
        raise ValueError(f"Output weights mapped to unexpected shards: {mismatched[:5]}")


def _write_checkpoint_metadata(
    src_dir: str,
    dst_dir: str,
    shard_results: list[ShardResult],
    *,
    src_weight_map: dict[str, str],
    total_source_shards: int,
    partial: bool,
    scope: QuantizationScope,
    scale_mode: ScaleMode,
    aux_files_copied: list[str],
    elapsed: float,
) -> dict[str, Any]:
    new_weight_map = {key: result.shard_name for result in shard_results for key in result.weight_keys}
    selected_shards = {result.shard_name for result in shard_results}
    _validate_output_weight_map(src_weight_map, selected_shards, new_weight_map, scope)

    total_tensor_bytes = sum(result.tensor_bytes_total for result in shard_results)
    total_src_bytes = sum(result.src_file_bytes for result in shard_results)
    total_dst_bytes = sum(result.dst_file_bytes for result in shard_results)
    family_summary = _summarize_families(shard_results)

    if not partial:
        _write_json(
            prefix_join(dst_dir, "model.safetensors.index.json"),
            {"metadata": {"total_size": total_tensor_bytes}, "weight_map": new_weight_map},
        )
        cfg = _read_json(prefix_join(src_dir, "config.json"))
        cfg["quantization_config"] = build_quantization_config(scope=scope)
        _write_json(prefix_join(dst_dir, "config.json"), cfg)

    manifest: dict[str, Any] = {
        "source": src_dir,
        "destination": dst_dir,
        "format": "compressed-tensors-mxfp8",
        "partial": partial,
        "scope": scope.value,
        "scale_mode": scale_mode.value,
        "block_size": MXFP8_BLOCK_SIZE,
        "value_dtype": "float8_e4m3fn",
        "scale_dtype": "uint8_e8m0",
        "num_shards": len(shard_results),
        "total_source_shards": total_source_shards,
        "total_src_bytes": total_src_bytes,
        "total_dst_bytes": total_dst_bytes,
        "compression_ratio": total_src_bytes / max(total_dst_bytes, 1),
        "elapsed_seconds": elapsed,
        "aux_files_copied": aux_files_copied,
        "family_summary": family_summary,
        "shards": [
            {
                "shard_name": result.shard_name,
                "dst_file_bytes": result.dst_file_bytes,
                "sha256": result.sha256,
                "quantized_count": result.quantized_count,
                "kept_count": result.kept_count,
            }
            for result in shard_results
        ],
    }
    _write_json(prefix_join(dst_dir, "mxfp8_quant_manifest.json"), manifest)
    return manifest


def quantize_checkpoint(
    src_dir: str,
    dst_dir: str,
    *,
    scope: QuantizationScope = QuantizationScope.EXPERTS_ONLY,
    scale_mode: ScaleMode = ScaleMode.MSE,
    num_workers: int | None = None,
    max_shards: int | None = None,
) -> dict[str, Any]:
    """Quantize a sharded BF16 GrugMoE checkpoint into a compressed-tensors MXFP8 checkpoint.

    When ``max_shards`` is set (smoke testing), final serving metadata (``config.json`` and
    ``model.safetensors.index.json``) is omitted and the manifest is marked ``partial=True`` so
    a partial output cannot be mistaken for a complete checkpoint.
    """
    t_start = time.monotonic()
    dst_fs, dst_path = filesystem_for(dst_dir)
    dst_fs.makedirs(dst_path, exist_ok=True)
    dst_fs.makedirs(prefix_join(dst_path, "_quant_stats"), exist_ok=True)

    index = _read_json(prefix_join(src_dir, "model.safetensors.index.json"))
    src_weight_map: dict[str, str] = index["weight_map"]
    all_shards = sorted(set(src_weight_map.values()))
    total_source_shards = len(all_shards)
    partial = max_shards is not None
    selected_shards = all_shards[:max_shards] if max_shards is not None else all_shards
    if not selected_shards:
        raise ValueError("No shards selected for quantization")

    use_cuda = torch.cuda.is_available()
    worker_count = torch.cuda.device_count() if (num_workers is None and use_cuda) else (num_workers or 1)
    worker_count = max(1, min(worker_count, len(selected_shards)))
    logger.info(
        "Quantizing %d/%d shards from %s -> %s (scope=%s, scale_mode=%s, workers=%d, cuda=%s, partial=%s)",
        len(selected_shards),
        total_source_shards,
        src_dir,
        dst_dir,
        scope.value,
        scale_mode.value,
        worker_count,
        use_cuda,
        partial,
    )

    shard_results = _run_shard_workers(
        selected_shards,
        src_dir,
        dst_dir,
        scope=scope,
        scale_mode=scale_mode,
        num_workers=worker_count,
        use_cuda=use_cuda,
    )
    shard_results.sort(key=lambda result: result.shard_name)
    aux_files = [] if partial else _copy_auxiliary_files(src_dir, dst_dir)
    elapsed = time.monotonic() - t_start
    manifest = _write_checkpoint_metadata(
        src_dir,
        dst_dir,
        shard_results,
        src_weight_map=src_weight_map,
        total_source_shards=total_source_shards,
        partial=partial,
        scope=scope,
        scale_mode=scale_mode,
        aux_files_copied=aux_files,
        elapsed=elapsed,
    )
    logger.info(
        "DONE in %.1fs: %d shards, %.2f GB -> %.2f GB (%.2fx). Family SNR (dB): %s",
        elapsed,
        len(shard_results),
        manifest["total_src_bytes"] / 1e9,
        manifest["total_dst_bytes"] / 1e9,
        manifest["compression_ratio"],
        {k: round(float(v["snr_db"]), 2) for k, v in manifest["family_summary"].items()},
    )
    return manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(processName)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Offline streaming GPU MXFP8 quantizer for GrugMoE checkpoints.")
    parser.add_argument("--src", required=True, help="Source BF16 checkpoint directory (s3://, gs://, or local path)")
    parser.add_argument("--dst", required=True, help="Destination MXFP8 checkpoint directory")
    parser.add_argument(
        "--scope",
        choices=[s.value for s in QuantizationScope],
        default=QuantizationScope.EXPERTS_ONLY.value,
        help="Weight families to quantize (default: experts_only)",
    )
    parser.add_argument(
        "--scale-mode",
        choices=[m.value for m in ScaleMode],
        default=ScaleMode.MSE.value,
        help="E8M0 per-block scale selection mode (default: mse)",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="Number of GPU worker processes")
    parser.add_argument("--max-shards", type=int, default=None, help="Optional limit on shards for smoke testing")
    args = parser.parse_args()
    quantize_checkpoint(
        src_dir=args.src,
        dst_dir=args.dst,
        scope=QuantizationScope(args.scope),
        scale_mode=ScaleMode(args.scale_mode),
        num_workers=args.num_workers,
        max_shards=args.max_shards,
    )


if __name__ == "__main__":
    main()
