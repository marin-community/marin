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
class HemaxExportSpec:
    """Declarative expectations passed to `hemax export-check --spec`."""

    model_type: str | None = None
    architectures: tuple[str, ...] = ()
    vocab_size: int | None = None
    max_position_embeddings: int | None = None
    rope_theta: float | None = None
    sliding_window: int | None = None
    num_experts_per_tok: int | None = None
    expected_dtype: str | None = None
    expected_stop_tokens: tuple[str, ...] = ()
    require_tokenizer: bool = True
    require_generation_config: bool = True
    marin_upload: bool = False

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "require_tokenizer": self.require_tokenizer,
            "require_generation_config": self.require_generation_config,
            "marin_upload": self.marin_upload,
        }
        if self.model_type is not None:
            payload["model_type"] = self.model_type
        if self.architectures:
            payload["architectures"] = list(self.architectures)
        if self.vocab_size is not None and self.vocab_size > 0:
            payload["vocab_size"] = self.vocab_size
        if self.max_position_embeddings is not None and self.max_position_embeddings > 0:
            payload["max_position_embeddings"] = self.max_position_embeddings
        if self.rope_theta is not None and self.rope_theta > 0.0:
            payload["rope_theta"] = self.rope_theta
        if self.sliding_window is not None and self.sliding_window > 0:
            payload["sliding_window"] = self.sliding_window
        if self.num_experts_per_tok is not None and self.num_experts_per_tok > 0:
            payload["num_experts_per_tok"] = self.num_experts_per_tok
        if self.expected_dtype is not None:
            payload["expected_dtype"] = self.expected_dtype
        if self.expected_stop_tokens:
            payload["expected_stop_tokens"] = list(self.expected_stop_tokens)
        return payload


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
            return candidate.resolve()
        raise FileNotFoundError(f"Configured hemax binary does not exist: {candidate}")
    found = shutil.which("hemax")
    if found is not None:
        return Path(found).resolve()
    raise FileNotFoundError(
        "hemax binary not found on PATH; install a verified release via "
        "https://github.com/hammer/hemax/blob/main/scripts/install_hemax.sh"
    )


def _merge_config_overrides(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_config_overrides(existing, value)
        else:
            merged[key] = value
    return merged


def build_export_spec(
    model_config: LmConfig,
    *,
    vocab_size: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    expected_dtype: str | None = None,
    require_tokenizer: bool = True,
    marin_upload: bool = False,
    expected_stop_tokens: tuple[str, ...] = (),
) -> HemaxExportSpec:
    """Derive a `HemaxExportSpec` from an `HFCompatConfig`."""
    if not isinstance(model_config, HFCompatConfig):
        raise TypeError(f"build_export_spec requires an HFCompatConfig; got {type(model_config).__name__}")

    hf_dict = model_config.to_hf_config(
        vocab_size if vocab_size is not None and vocab_size > 0 else 1,
    ).to_dict()
    if config_overrides is not None:
        hf_dict = _merge_config_overrides(hf_dict, config_overrides)

    architectures = tuple(str(arch) for arch in hf_dict.get("architectures") or ())

    rope_params = hf_dict.get("rope_parameters")
    raw_theta = hf_dict.get("rope_theta")
    if raw_theta is None and isinstance(rope_params, Mapping):
        raw_theta = rope_params.get("rope_theta")
    rope_theta = float(raw_theta) if raw_theta is not None and float(raw_theta) > 0.0 else None

    sliding_window: int | None = None
    if hf_dict.get("use_sliding_window"):
        raw_window = hf_dict.get("sliding_window")
        if raw_window is not None and int(raw_window) > 0:
            sliding_window = int(raw_window)

    raw_top_k = hf_dict.get("num_experts_per_tok")
    num_experts_per_tok = int(raw_top_k) if raw_top_k is not None and int(raw_top_k) > 0 else None

    max_pos = int(hf_dict.get("max_position_embeddings") or 0)
    return HemaxExportSpec(
        model_type=str(hf_dict["model_type"]),
        architectures=architectures,
        vocab_size=int(vocab_size) if vocab_size is not None and vocab_size > 0 else None,
        max_position_embeddings=max_pos if max_pos > 0 else None,
        rope_theta=rope_theta,
        sliding_window=sliding_window,
        num_experts_per_tok=num_experts_per_tok,
        expected_dtype=expected_dtype,
        expected_stop_tokens=tuple(expected_stop_tokens),
        require_tokenizer=require_tokenizer,
        require_generation_config=True,
        marin_upload=marin_upload,
    )


def _str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"expected list[str] for {field_name}")
    return tuple(value)


def _parse_audit_result(payload: Any, export_str: str, returncode: int) -> HemaxExportAuditResult:
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"hemax export-check emitted unexpected JSON root {type(payload).__name__} (exit {returncode})"
        )
    try:
        return HemaxExportAuditResult(
            passed=bool(payload.get("passed", False)),
            directory=str(payload.get("dir", export_str)),
            model_type=str(payload.get("model_type", "")),
            architectures=_str_tuple(payload.get("architectures"), "architectures"),
            vocab_size=int(payload.get("vocab_size", 0)),
            hidden_size=int(payload.get("hidden_size", 0)),
            max_position_embeddings=int(payload.get("max_position_embeddings", 0)),
            torch_dtype=str(payload.get("torch_dtype", "")),
            shards=int(payload.get("shards", 0)),
            tensors=int(payload.get("tensors", 0)),
            total_bytes=int(payload.get("total_bytes", 0)),
            errors=_str_tuple(payload.get("errors"), "errors"),
            warnings=_str_tuple(payload.get("warnings"), "warnings"),
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"hemax export-check emitted malformed fields (exit {returncode}): {exc}") from exc


def verify_hf_export_with_hemax(
    export_dir: str | Path,
    *,
    spec: HemaxExportSpec | None = None,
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
        cmd.extend(["--spec", json.dumps(spec.to_json_dict(), separators=(",", ":"))])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(f"hemax export-check exited {proc.returncode} without JSON output: {proc.stderr.strip()}")

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"hemax export-check emitted invalid JSON (exit {proc.returncode}): {stdout[:200]}") from exc

    result = _parse_audit_result(payload, export_str, proc.returncode)
    if proc.returncode != 0 or not result.passed:
        detail = "; ".join(result.errors) if result.errors else proc.stderr.strip()
        raise RuntimeError(f"hemax export-check failed for {export_str}: {detail}")
    return result
