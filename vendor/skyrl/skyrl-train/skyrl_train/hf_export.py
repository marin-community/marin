"""Durable requests for exporting immutable training checkpoints to Hugging Face format."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from enum import Enum

from loguru import logger
from marinskyrl.checkpoint_paths import HF_EXPORT_REQUEST_FILENAME
from rigging.filesystem.conditional_object import conditional_object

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


class _WriteMode(Enum):
    REPLACE = "replace"


def write_hf_export_request(
    request: HFExportRequest, *, expected_version: str | None | _WriteMode = _WriteMode.REPLACE
) -> str:
    """Persist a request, returning the version for a conditional write or the path otherwise."""
    path = hf_export_request_path(request.checkpoint_path)
    payload = asdict(request)
    payload["status"] = request.status.value
    data = json.dumps(payload, sort_keys=True).encode("utf-8")
    if not isinstance(expected_version, _WriteMode):
        return conditional_object(path).write(data, expected_version=expected_version)
    io.write_bytes_atomic(path, data)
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
