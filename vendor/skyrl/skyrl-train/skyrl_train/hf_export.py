"""Durable requests for exporting immutable training checkpoints to Hugging Face format."""

from __future__ import annotations

import json
import os
from contextlib import suppress
from dataclasses import asdict

from loguru import logger
from marinskyrl.checkpoint_paths import HF_EXPORT_REQUEST_FILENAME, checkpoint_scores_path
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.storage_path import StoragePath

from skyrl_train.io import io
from skyrl_train.checkpoint_listing import extract_step_from_path, list_checkpoint_dirs
from skyrl_train.hf_export_schema import (
    HF_EXPORT_REQUEST_SCHEMA_VERSION,
    HFExportRequest,
    HFExportStatus,
    HFUploadMode,
)


def hf_export_request_path(checkpoint_path: str) -> str:
    return os.path.join(checkpoint_path, HF_EXPORT_REQUEST_FILENAME)


def encode_hf_export_request(request: HFExportRequest) -> bytes:
    """Encode a durable export request."""
    return json.dumps(asdict(request), sort_keys=True).encode("utf-8")


def write_hf_export_request(request: HFExportRequest) -> str:
    """Persist an export request and return its path."""
    path = hf_export_request_path(request.checkpoint_path)
    io.write_bytes_atomic(path, encode_hf_export_request(request))
    return path


def decode_hf_export_request(data: str | bytes, path: str) -> HFExportRequest:
    """Parse a durable export request and validate its schema version."""
    payload = json.loads(data)
    payload["status"] = HFExportStatus(payload["status"])
    payload["hf_upload_mode"] = HFUploadMode(payload["hf_upload_mode"])
    request = HFExportRequest(**payload)
    if request.schema_version != HF_EXPORT_REQUEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported HF export request schema {request.schema_version} at {path}; "
            f"expected {HF_EXPORT_REQUEST_SCHEMA_VERSION}"
        )
    return request


def read_hf_export_request(checkpoint_path: str) -> HFExportRequest | None:
    path = hf_export_request_path(checkpoint_path)
    if not io.exists(path):
        return None
    with io.open_file(path, "r") as source:
        return decode_hf_export_request(source.read(), path)


def release_checkpoint_score_exports(
    checkpoint_root: str, run_output: StoragePath, attempt_id: str, *, abandoned: bool
) -> None:
    """Release in-progress scoring requests of the chosen group of attempts."""
    scores = checkpoint_scores_path(run_output)
    for directory in list_checkpoint_dirs(checkpoint_root):
        marker = conditional_object(hf_export_request_path(os.path.join(checkpoint_root, directory)))
        try:
            if (stored := marker.read()) is None:
                continue
            request = decode_hf_export_request(stored.data, marker.path)
            attempt_dir = StoragePath(request.export_path).parent
            if (
                request.status == HFExportStatus.IN_PROGRESS
                and attempt_dir.parent == scores
                and (attempt_dir == scores / attempt_id) != abandoned
            ):
                failed = request.with_status(HFExportStatus.FAILED, last_exit_code=1)
                with suppress(ConditionalWriteError):
                    marker.write(encode_hf_export_request(failed), expected_version=stored.version)
        except (OSError, KeyError, TypeError, ValueError):
            logger.exception("Could not reconcile export request at {}", marker.path)


def protected_hf_export_steps(checkpoint_base_path: str, *, strict: bool = False) -> set[int]:
    """Return steps whose pending, active, or unreadable requests prevent cleanup."""
    protected: set[int] = set()
    for directory in list_checkpoint_dirs(checkpoint_base_path, strict=strict):
        checkpoint_path = os.path.join(checkpoint_base_path, directory)
        try:
            request = read_hf_export_request(checkpoint_path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            step = extract_step_from_path(checkpoint_path)
            if step >= 0:
                protected.add(step)
            logger.warning(f"Protecting checkpoint with unreadable HF export request at {checkpoint_path}: {error}")
            continue
        if request is not None and request.status in (HFExportStatus.PENDING, HFExportStatus.IN_PROGRESS):
            protected.add(request.step)
    return protected
