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
import dataclasses
import hashlib
import json
import logging
import math
import re
import tempfile
import time
import traceback
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8
MXFP8_BLOCK_SIZE = 32
FP8_E4M3_MAX = float(torch.finfo(MXFP8_VALUE_DTYPE).max)  # 448.0
FP32_TINY = float(torch.finfo(torch.float32).tiny)
E8M0_EXPONENT_BIAS = 127.0
E8M0_MAX_FINITE_CODE = 254.0
_IO_CHUNK_BYTES = 16 * 1024 * 1024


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
    """Error and scale-selection statistics for one quantized tensor."""

    sq_err: float
    sq_norm: float
    max_abs_err: float
    num_elements: int
    num_lower_scale_blocks: int
    num_blocks: int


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

    num_blocks = k // MXFP8_BLOCK_SIZE
    x_fp32 = weight.to(torch.float32)
    x_blocked = x_fp32.view(m, num_blocks, MXFP8_BLOCK_SIZE)

    amax = x_blocked.abs().amax(dim=-1).clamp(min=FP32_TINY)
    sb_ceil = (torch.ceil(torch.log2(amax / FP8_E4M3_MAX)) + E8M0_EXPONENT_BIAS).clamp(0.0, E8M0_MAX_FINITE_CODE)

    def _quant_with_sb(sb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rescale = torch.exp2(E8M0_EXPONENT_BIAS - sb).unsqueeze(-1)
        descale = torch.exp2(sb - E8M0_EXPONENT_BIAS).unsqueeze(-1)
        q = (x_blocked * rescale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(MXFP8_VALUE_DTYPE)
        dq = q.to(torch.float32) * descale
        return q, dq

    q_ceil, dq_ceil = _quant_with_sb(sb_ceil)

    if scale_mode is ScaleMode.CEIL:
        q_best, dq_best, sb_best = q_ceil, dq_ceil, sb_ceil
        num_lower = 0
    elif scale_mode is ScaleMode.MSE:
        sb_low = (sb_ceil - 1.0).clamp(0.0, E8M0_MAX_FINITE_CODE)
        q_low, dq_low = _quant_with_sb(sb_low)
        err_ceil = (x_blocked - dq_ceil).square().sum(dim=-1)
        err_low = (x_blocked - dq_low).square().sum(dim=-1)
        use_low = err_low < err_ceil
        num_lower = int(use_low.sum().item())
        sb_best = torch.where(use_low, sb_low, sb_ceil)
        q_best = torch.where(use_low.unsqueeze(-1), q_low, q_ceil)
        dq_best = torch.where(use_low.unsqueeze(-1), dq_low, dq_ceil)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    diff = x_blocked - dq_best
    sq_err = float(diff.square().sum(dtype=torch.float64).item())
    sq_norm = float(x_blocked.square().sum(dtype=torch.float64).item())
    max_abs_err = float(diff.abs().amax().item())

    q_weight = q_best.view(m, k).contiguous()
    scales = sb_best.to(MXFP8_SCALE_DTYPE).view(m, num_blocks).contiguous()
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
        while chunk := f.read(_IO_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _download_file(src_url: str, local_path: Path) -> None:
    fs, path = filesystem_for(src_url)
    with fs.open(path, "rb") as rf, local_path.open("wb") as wf:
        while chunk := rf.read(_IO_CHUNK_BYTES):
            wf.write(chunk)


def _upload_file(local_path: Path, dst_url: str) -> None:
    fs, path = filesystem_for(dst_url)
    with local_path.open("rb") as rf, fs.open(path, "wb") as wf:
        while chunk := rf.read(_IO_CHUNK_BYTES):
            wf.write(chunk)


def _exists_with_size(url: str, expected_size: int | None = None) -> bool:
    fs, path = filesystem_for(url)
    if not fs.exists(path):
        return False
    if expected_size is None:
        return True
    info = fs.info(path)
    return int(info.get("size", -1)) == expected_size


def _read_json(url: str) -> dict[str, Any]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _write_json(url: str, payload: dict[str, Any]) -> None:
    fs, path = filesystem_for(url)
    with fs.open(path, "wb") as f:
        f.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _empty_family_aggregate() -> dict[str, float]:
    return {
        "sq_err": 0.0,
        "sq_norm": 0.0,
        "max_abs_err": 0.0,
        "num_elements": 0.0,
        "num_lower_scale_blocks": 0.0,
        "num_blocks": 0.0,
        "num_tensors": 0.0,
    }


def _accumulate_stats(agg: dict[str, float], stats: dict[str, float] | QuantizationStats) -> None:
    if isinstance(stats, QuantizationStats):
        values = dataclasses.asdict(stats)
        num_tensors = 1.0
    else:
        values = stats
        num_tensors = stats["num_tensors"]
    agg["sq_err"] += values["sq_err"]
    agg["sq_norm"] += values["sq_norm"]
    agg["max_abs_err"] = max(agg["max_abs_err"], values["max_abs_err"])
    agg["num_elements"] += values["num_elements"]
    agg["num_lower_scale_blocks"] += values["num_lower_scale_blocks"]
    agg["num_blocks"] += values["num_blocks"]
    agg["num_tensors"] += num_tensors


def process_shard(
    shard_name: str,
    src_dir: str,
    dst_dir: str,
    device: torch.device,
    scale_mode: ScaleMode,
    scope: QuantizationScope,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Download, quantize on ``device``, upload, and return shard metadata and stats."""
    stats_url = prefix_join(dst_dir, f"_quant_stats/{shard_name}.json")
    dst_shard_url = prefix_join(dst_dir, shard_name)

    if _exists_with_size(stats_url):
        cached = _read_json(stats_url)
        if (
            cached.get("scope") == scope.value
            and cached.get("scale_mode") == scale_mode.value
            and _exists_with_size(dst_shard_url, cached.get("dst_file_bytes"))
        ):
            logger.info("Skipping already completed shard %s", shard_name)
            return cached

    t0 = time.monotonic()
    local_in = tmp_dir / f"in_{shard_name}"
    local_out = tmp_dir / f"out_{shard_name}"
    try:
        _download_file(prefix_join(src_dir, shard_name), local_in)
        t_dl = time.monotonic() - t0
        src_file_bytes = local_in.stat().st_size

        tensors = load_file(str(local_in), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        family_stats: dict[str, dict[str, float]] = {}
        tensor_bytes_total = 0
        quantized_count = 0
        kept_count = 0

        for name, tensor in tensors.items():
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
                _accumulate_stats(family_stats.setdefault(family, _empty_family_aggregate()), stats)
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
        _upload_file(local_out, dst_shard_url)
        t_total = time.monotonic() - t0

        result = {
            "shard_name": shard_name,
            "scope": scope.value,
            "scale_mode": scale_mode.value,
            "src_file_bytes": src_file_bytes,
            "dst_file_bytes": dst_file_bytes,
            "tensor_bytes_total": tensor_bytes_total,
            "sha256": sha256,
            "weight_keys": sorted(out_tensors.keys()),
            "quantized_count": quantized_count,
            "kept_count": kept_count,
            "family_stats": family_stats,
        }
        _write_json(stats_url, result)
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


def _worker_main(
    worker_idx: int,
    shards: list[str],
    src_dir: str,
    dst_dir: str,
    scale_mode: ScaleMode,
    scope: QuantizationScope,
    use_cuda: bool,
    result_queue: Any,
) -> None:
    try:
        device = torch.device(f"cuda:{worker_idx}") if use_cuda else torch.device("cpu")
        if use_cuda:
            torch.cuda.set_device(device)
        with tempfile.TemporaryDirectory(prefix=f"mxfp8_w{worker_idx}_") as tmp:
            tmp_dir = Path(tmp)
            results = [
                process_shard(shard_name, src_dir, dst_dir, device, scale_mode, scope, tmp_dir)
                for shard_name in shards
            ]
            result_queue.put(("ok", worker_idx, results))
    except Exception:
        result_queue.put(("err", worker_idx, traceback.format_exc()))
        raise


def quantize_checkpoint(
    src_dir: str,
    dst_dir: str,
    *,
    scope: QuantizationScope = QuantizationScope.EXPERTS_ONLY,
    scale_mode: ScaleMode = ScaleMode.MSE,
    num_workers: int | None = None,
    max_shards: int | None = None,
) -> dict[str, Any]:
    """Quantize a sharded BF16 GrugMoE checkpoint into a compressed-tensors MXFP8 checkpoint."""
    t_start = time.monotonic()
    src_fs, src_path = filesystem_for(src_dir)
    dst_fs, dst_path = filesystem_for(dst_dir)
    dst_fs.makedirs(dst_path, exist_ok=True)
    dst_fs.makedirs(prefix_join(dst_path, "_quant_stats"), exist_ok=True)

    index = _read_json(prefix_join(src_dir, "model.safetensors.index.json"))
    all_shards = sorted(set(index["weight_map"].values()))
    if max_shards is not None:
        all_shards = all_shards[:max_shards]

    use_cuda = torch.cuda.is_available()
    if num_workers is None:
        num_workers = torch.cuda.device_count() if use_cuda else 1
    num_workers = max(1, min(num_workers, len(all_shards)))
    logger.info(
        "Quantizing %d shards from %s -> %s (scope=%s, scale_mode=%s, workers=%d, cuda=%s)",
        len(all_shards),
        src_dir,
        dst_dir,
        scope.value,
        scale_mode.value,
        num_workers,
        use_cuda,
    )

    shard_results: list[dict[str, Any]] = []
    if num_workers == 1:
        device = torch.device("cuda:0") if use_cuda else torch.device("cpu")
        with tempfile.TemporaryDirectory(prefix="mxfp8_w0_") as tmp:
            tmp_dir = Path(tmp)
            for shard_name in all_shards:
                shard_results.append(process_shard(shard_name, src_dir, dst_dir, device, scale_mode, scope, tmp_dir))
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        buckets: list[list[str]] = [[] for _ in range(num_workers)]
        for i, shard_name in enumerate(all_shards):
            buckets[i % num_workers].append(shard_name)
        procs = []
        for w in range(num_workers):
            p = ctx.Process(
                target=_worker_main,
                args=(w, buckets[w], src_dir, dst_dir, scale_mode, scope, use_cuda, q),
                name=f"gpu-worker-{w}",
            )
            p.start()
            procs.append(p)
        for _ in range(num_workers):
            status, w_idx, payload = q.get()
            if status != "ok":
                for p in procs:
                    p.terminate()
                raise RuntimeError(f"Worker gpu-worker-{w_idx} failed:\n{payload}")
            shard_results.extend(payload)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker {p.name} exited with code {p.exitcode}")

    shard_results.sort(key=lambda r: r["shard_name"])

    new_weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    total_src_bytes = 0
    total_dst_bytes = 0
    agg_families: dict[str, dict[str, float]] = {}

    for r in shard_results:
        shard_name = r["shard_name"]
        for key in r["weight_keys"]:
            new_weight_map[key] = shard_name
        total_tensor_bytes += int(r["tensor_bytes_total"])
        total_src_bytes += int(r["src_file_bytes"])
        total_dst_bytes += int(r["dst_file_bytes"])
        for fam, st in r["family_stats"].items():
            _accumulate_stats(agg_families.setdefault(fam, _empty_family_aggregate()), st)

    family_summary: dict[str, dict[str, float]] = {}
    for fam, a in sorted(agg_families.items()):
        rel_l2 = math.sqrt(a["sq_err"] / max(a["sq_norm"], 1e-30))
        snr_db = 10.0 * math.log10(max(a["sq_norm"], 1e-30) / max(a["sq_err"], 1e-30))
        rmse = math.sqrt(a["sq_err"] / max(a["num_elements"], 1.0))
        lower_frac = a["num_lower_scale_blocks"] / max(a["num_blocks"], 1.0)
        family_summary[fam] = {
            "num_tensors": int(a["num_tensors"]),
            "num_elements": int(a["num_elements"]),
            "rmse": rmse,
            "rel_l2_error": rel_l2,
            "snr_db": snr_db,
            "max_abs_err": a["max_abs_err"],
            "lower_scale_block_frac": lower_frac,
        }

    new_index = {
        "metadata": {"total_size": total_tensor_bytes},
        "weight_map": new_weight_map,
    }
    _write_json(prefix_join(dst_dir, "model.safetensors.index.json"), new_index)

    cfg = _read_json(prefix_join(src_dir, "config.json"))
    cfg["quantization_config"] = build_quantization_config(scope=scope)
    _write_json(prefix_join(dst_dir, "config.json"), cfg)

    entries = src_fs.ls(src_path, detail=True)
    skip_names = {"config.json", "model.safetensors.index.json"}
    aux_copied: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mxfp8_aux_") as tmp:
        tmp_dir = Path(tmp)
        for entry in entries:
            if entry.get("type") == "directory":
                continue
            name = entry["name"].rstrip("/").rsplit("/", 1)[-1]
            if name in skip_names or name.endswith(".safetensors") or name.startswith("."):
                continue
            local_aux = tmp_dir / name
            _download_file(prefix_join(src_dir, name), local_aux)
            _upload_file(local_aux, prefix_join(dst_dir, name))
            aux_copied.append(name)

    elapsed = time.monotonic() - t_start
    manifest = {
        "source": src_dir,
        "destination": dst_dir,
        "format": "compressed-tensors-mxfp8",
        "scope": scope.value,
        "scale_mode": scale_mode.value,
        "block_size": MXFP8_BLOCK_SIZE,
        "value_dtype": "float8_e4m3fn",
        "scale_dtype": "uint8_e8m0",
        "num_shards": len(shard_results),
        "total_src_bytes": total_src_bytes,
        "total_dst_bytes": total_dst_bytes,
        "compression_ratio": total_src_bytes / max(total_dst_bytes, 1),
        "elapsed_seconds": elapsed,
        "aux_files_copied": sorted(aux_copied),
        "family_summary": family_summary,
        "shards": [
            {
                "shard_name": r["shard_name"],
                "dst_file_bytes": r["dst_file_bytes"],
                "sha256": r["sha256"],
                "quantized_count": r["quantized_count"],
                "kept_count": r["kept_count"],
            }
            for r in shard_results
        ],
    }
    _write_json(prefix_join(dst_dir, "mxfp8_quant_manifest.json"), manifest)
    logger.info(
        "DONE in %.1fs: %d shards, %.2f GB -> %.2f GB (%.2fx). Family SNR (dB): %s",
        elapsed,
        len(shard_results),
        total_src_bytes / 1e9,
        total_dst_bytes / 1e9,
        manifest["compression_ratio"],
        {k: round(v["snr_db"], 2) for k, v in family_summary.items()},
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
