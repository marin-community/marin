# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-upload Hugging Face export verification backed by the native `hemax export-check` CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from levanter.compat.hf_checkpoints import HFCompatConfig
from levanter.models.lm_model import LmConfig


@dataclass(frozen=True)
class HemaxExportAuditResult:
    """Structured outcome parsed from `hemax export-check` JSON output."""

    passed: bool
    directory: str
    model_type: str
    architectures: tuple[str, ...]
    vocab_size: int
    hidden_size: int
    max_position_embeddings: int
    torch_dtype: str
    shards: int
    tensors: int
    total_bytes: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def resolve_hemax_binary(hemax_binary: str | Path | None = None) -> Path:
    """Locate the native `hemax` CLI binary or raise `FileNotFoundError`."""
    if hemax_binary is not None:
        candidate = Path(hemax_binary)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Configured hemax binary does not exist: {candidate}")
    found = shutil.which("hemax")
    if found is not None:
        return Path(found)
    raise FileNotFoundError(
        "hemax binary not found on PATH; install a verified release via "
        "https://github.com/hammer/hemax/blob/main/scripts/install_hemax.sh"
    )


def build_export_spec(
    model_config: LmConfig,
    *,
    vocab_size: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    expected_dtype: str | None = None,
    marin_upload: bool = False,
    expected_stop_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Derive a `hemax export-check --spec` dictionary from an `HFCompatConfig`."""
    if not isinstance(model_config, HFCompatConfig):
        raise TypeError(f"build_export_spec requires an HFCompatConfig; got {type(model_config).__name__}")

    hf_dict = model_config.to_hf_config(
        vocab_size if vocab_size is not None and vocab_size > 0 else 1,
        config_overrides=dict(config_overrides) if config_overrides is not None else None,
    ).to_dict()

    spec: dict[str, Any] = {
        "model_type": str(hf_dict["model_type"]),
        "max_position_embeddings": int(hf_dict.get("max_position_embeddings") or 0),
        "require_tokenizer": True,
        "require_generation_config": True,
        "marin_upload": bool(marin_upload),
    }

    architectures = hf_dict.get("architectures")
    if architectures:
        spec["architectures"] = list(architectures)

    rope_params = hf_dict.get("rope_parameters")
    theta = hf_dict.get("rope_theta")
    if theta is None and isinstance(rope_params, Mapping):
        theta = rope_params.get("rope_theta")
    if theta is not None and float(theta) > 0.0:
        spec["rope_theta"] = float(theta)

    if vocab_size is not None and vocab_size > 0:
        spec["vocab_size"] = int(vocab_size)
    if expected_dtype is not None:
        spec["expected_dtype"] = expected_dtype

    if hf_dict.get("use_sliding_window"):
        window = hf_dict.get("sliding_window")
        if window is not None and int(window) > 0:
            spec["sliding_window"] = int(window)

    top_k = hf_dict.get("num_experts_per_tok")
    if top_k is not None and int(top_k) > 0:
        spec["num_experts_per_tok"] = int(top_k)

    if expected_stop_tokens:
        spec["expected_stop_tokens"] = list(expected_stop_tokens)
    return spec


def verify_hf_export_with_hemax(
    export_dir: str | Path,
    *,
    spec: Mapping[str, Any] | None = None,
    marin_upload: bool = False,
    hemax_binary: str | Path | None = None,
) -> HemaxExportAuditResult:
    """Run `hemax export-check` on a local Hugging Face export directory.

    Raises:
        ValueError: If `export_dir` is a remote URL (gs://, s3://) rather than a local directory.
        FileNotFoundError: If `hemax` cannot be found.
        RuntimeError: If `hemax export-check` reports any validation error or malformed output.
    """
    export_str = str(export_dir)
    if "://" in export_str:
        raise ValueError(
            "hemax export-check requires a local export directory "
            f"(avoid copying large remote artifacts); got {export_str!r}"
        )

    binary = resolve_hemax_binary(hemax_binary)
    cmd = [str(binary), "export-check", export_str]
    if spec is not None:
        cmd.extend(["--spec", json.dumps(dict(spec), separators=(",", ":"))])
    if marin_upload:
        cmd.append("--marin-upload")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(f"hemax export-check exited {proc.returncode} without JSON output: {proc.stderr.strip()}")

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"hemax export-check emitted invalid JSON (exit {proc.returncode}): {stdout[:200]}") from exc

    result = HemaxExportAuditResult(
        passed=bool(payload.get("passed", False)),
        directory=str(payload.get("dir", export_str)),
        model_type=str(payload.get("model_type", "")),
        architectures=tuple(payload.get("architectures", [])),
        vocab_size=int(payload.get("vocab_size", 0)),
        hidden_size=int(payload.get("hidden_size", 0)),
        max_position_embeddings=int(payload.get("max_position_embeddings", 0)),
        torch_dtype=str(payload.get("torch_dtype", "")),
        shards=int(payload.get("shards", 0)),
        tensors=int(payload.get("tensors", 0)),
        total_bytes=int(payload.get("total_bytes", 0)),
        errors=tuple(payload.get("errors", [])),
        warnings=tuple(payload.get("warnings", [])),
    )
    if proc.returncode != 0 or not result.passed:
        detail = "; ".join(result.errors) if result.errors else proc.stderr.strip()
        raise RuntimeError(f"hemax export-check failed for {export_str}: {detail}")
    return result
