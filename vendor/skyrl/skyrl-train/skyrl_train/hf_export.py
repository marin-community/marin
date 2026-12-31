"""Durable requests for exporting immutable training checkpoints to Hugging Face format."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from time import time

from loguru import logger
from marinskyrl.checkpoint_paths import CHECKPOINT_SCORES_DIRECTORY, HF_EXPORT_REQUEST_FILENAME
from marinskyrl.checkpoint_paths import score_export_lease_path as score_export_lease_path
from rigging.filesystem.distributed_lock import create_lock
from rigging.filesystem.storage_path import StoragePath

from skyrl_train.io import io
from skyrl_train.checkpoint_listing import extract_step_from_path, list_checkpoint_dirs
from skyrl_train.hf_export_schema import (
    DEFAULT_HF_EXPORT_TIMEOUT,
    HF_EXPORT_REQUEST_SCHEMA_VERSION,
    HFExportRequest,
    HFExportStatus,
    HFUploadMode,
)


def hf_export_request_path(checkpoint_path: str) -> str:
    return os.path.join(checkpoint_path, HF_EXPORT_REQUEST_FILENAME)


def write_hf_export_request(request: HFExportRequest) -> str:
    """Persist an export request and return its path."""
    path = hf_export_request_path(request.checkpoint_path)
    io.write_bytes_atomic(path, json.dumps(asdict(request), sort_keys=True).encode("utf-8"))
    return path


def read_hf_export_request(checkpoint_path: str) -> HFExportRequest | None:
    path = hf_export_request_path(checkpoint_path)
    if not io.exists(path):
        return None
    with io.open_file(path, "r") as source:
        payload = json.load(source)
    payload["status"] = HFExportStatus(payload["status"])
    payload["hf_upload_mode"] = HFUploadMode(payload["hf_upload_mode"])
    request = HFExportRequest(**payload)
    if request.schema_version != HF_EXPORT_REQUEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported HF export request schema {request.schema_version} at {path}; "
            f"expected {HF_EXPORT_REQUEST_SCHEMA_VERSION}"
        )
    return request


def protected_hf_export_steps(checkpoint_base_path: str, *, strict: bool = False) -> set[int]:
    """Return steps protected by active scoring leases or training exports."""
    protected: set[int] = set()
    for directory in list_checkpoint_dirs(checkpoint_base_path, strict=strict):
        step = extract_step_from_path(directory)
        checkpoint_path = os.path.join(checkpoint_base_path, directory)
        try:
            if any(
                create_lock(path).has_active_holder()
                for path in (score_export_lease_path(checkpoint_path), os.path.join(checkpoint_path, "score_export.json"))
            ):
                protected.add(step)
                continue
            request = read_hf_export_request(checkpoint_path)
            if request is None or request.status not in (HFExportStatus.PENDING, HFExportStatus.IN_PROGRESS):
                continue
            if (
                request.status is HFExportStatus.IN_PROGRESS
                and StoragePath(request.export_path).parent.parent.name == CHECKPOINT_SCORES_DIRECTORY
            ):
                # Older scoring attempts stored their start time in the request object's modification time.
                request_time = StoragePath(hf_export_request_path(checkpoint_path)).mtime().timestamp()
                if time() >= request_time + (request.timeout or DEFAULT_HF_EXPORT_TIMEOUT):
                    continue
            protected.add(request.step)
        except (OSError, KeyError, TypeError, ValueError) as error:
            protected.add(step)
            logger.warning("Protecting checkpoint with unreadable export state at {}: {}", checkpoint_path, error)
    return protected
