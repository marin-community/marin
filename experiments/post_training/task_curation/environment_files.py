# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve declared environment input files into task-machine resources.

A pool row's ``ENVIRONMENT_FILES`` map and a Harbor package's ``environment/`` directory both name
files that belong in the task's working directory. Shellbox uploads every ``TaskResource`` from the
filesystem root at ``/<resource.path>``. A relative input path therefore has to be prefixed with the
task's working directory before it becomes a worker resource; otherwise the shared staging code puts
the file at ``/inputs/...`` while the task reads ``/workspace/inputs/...``.
"""

import base64
import binascii
import json
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath

from shellbox.image import InlineFile, TaskResource
from taskcompendium.models import ResourceGroups, TaskSpec

BASE64_PREFIX = "base64:"
DEFAULT_FILE_MODE = "0644"


def parse_environment_files(value: str | Mapping[str, str] | None) -> dict[str, str]:
    """Decode an inline ``ENVIRONMENT_FILES`` declaration into path -> payload strings.

    ``value`` is the pool's JSON text or an already-decoded mapping. Empty and missing declarations
    produce an empty map; malformed declarations fail rather than silently dropping task inputs.
    """
    if value is None:
        return {}
    if isinstance(value, str):
        if not value.strip():
            return {}
        parsed = json.loads(value)
    else:
        parsed = value
    if not isinstance(parsed, Mapping) or not all(
        isinstance(path, str) and path and isinstance(payload, str) for path, payload in parsed.items()
    ):
        raise ValueError("ENVIRONMENT_FILES must be a JSON object of nonempty path to string payload")
    return dict(parsed)


def decode_environment_payload(payload: str, path: str) -> bytes:
    """Decode one pool payload: ``base64:`` marks bytes and any other value is UTF-8 text."""
    if payload.startswith(BASE64_PREFIX):
        encoded = "".join(payload[len(BASE64_PREFIX) :].split())
        try:
            return base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError(f"Invalid base64 payload for environment file {path!r}") from error
    return payload.encode("utf-8")


def resource_from_bytes(path: str, data: bytes, mode: str = DEFAULT_FILE_MODE) -> TaskResource:
    """Build one inline resource at a validated root-relative path."""
    return TaskResource(
        path=path,
        source=InlineFile(content_base64=base64.b64encode(data).decode("ascii")),
        mode=mode,
    )


def workspace_resource_path(path: str, workdir: str | None) -> str:
    """Resolve a declared environment file path to the root-relative resource path.

    Absolute paths are already rooted at ``/``. Relative paths are relative to ``workdir`` and need an
    absolute working directory. Empty paths and parent traversal are rejected.
    """
    if not path or "\0" in path:
        raise ValueError(f"Invalid environment file path: {path!r}")
    declared = PurePosixPath(path)
    if declared.is_absolute():
        parts = declared.parts[1:]
    else:
        if workdir is None or not workdir.strip():
            raise ValueError(f"Environment file {path!r} is relative and needs a working directory")
        directory = PurePosixPath(workdir)
        if not directory.is_absolute():
            raise ValueError(f"Environment working directory must be absolute: {workdir!r}")
        parts = (*directory.parts[1:], *declared.parts)
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Environment file path escapes its root: {path!r}")
    return PurePosixPath(*parts).as_posix()


def _check_no_directory_collisions(paths: Sequence[str]) -> None:
    """Reject resources where one file path is an ancestor directory of another."""
    present = set(paths)
    for path in paths:
        for parent in PurePosixPath(path).parents:
            if parent.as_posix() in present:
                raise ValueError(f"Environment file path {path!r} collides with directory {parent.as_posix()!r}")


def environment_file_resources(
    files: Mapping[str, bytes],
    workdir: str | None,
    *,
    modes: Mapping[str, str] | None = None,
) -> tuple[TaskResource, ...]:
    """Turn environment file bytes into deterministic worker resources at their workspace paths."""
    resolved: dict[str, tuple[str, bytes]] = {}
    for declared_path in sorted(files):
        destination = workspace_resource_path(declared_path, workdir)
        if destination in resolved:
            raise ValueError(
                f"Environment files {resolved[destination][0]!r} and {declared_path!r} both resolve to {destination!r}"
            )
        resolved[destination] = (declared_path, files[declared_path])
    _check_no_directory_collisions(sorted(resolved))
    resources = []
    for destination in sorted(resolved):
        declared_path, data = resolved[destination]
        mode = DEFAULT_FILE_MODE if modes is None else modes.get(declared_path, DEFAULT_FILE_MODE)
        resources.append(resource_from_bytes(destination, data, mode))
    return tuple(resources)


def inline_environment_file_resources(
    value: str | Mapping[str, str] | None,
    workdir: str | None,
) -> tuple[TaskResource, ...]:
    """Decode an inline ``ENVIRONMENT_FILES`` declaration into workspace worker resources."""
    payloads = parse_environment_files(value)
    files = {path: decode_environment_payload(payload, path) for path, payload in payloads.items()}
    return environment_file_resources(files, workdir)


def with_environment_resources(task: TaskSpec, resources: Sequence[TaskResource]) -> TaskSpec:
    """Add environment input resources to a task's worker resources, rejecting conflicts.

    The operation is idempotent when an existing resource at the same path has the same content and
    mode. A differing existing resource or a file/directory collision raises instead of overwriting
    task files.
    """
    if not resources:
        return task
    new_by_path = {resource.path: resource for resource in resources}
    existing = {resource.path: resource for resource in (*task.resources.all, *task.resources.worker)}
    _check_no_directory_collisions(sorted({*existing, *new_by_path}))
    worker = list(task.resources.worker)
    for path in sorted(new_by_path):
        resource = new_by_path[path]
        current = existing.get(path)
        if current is not None:
            if current.source.content_base64 != resource.source.content_base64:
                raise ValueError(f"Environment file {path!r} conflicts with an existing task resource")
            current_mode = current.mode or DEFAULT_FILE_MODE
            if current_mode != resource.mode:
                raise ValueError(f"Environment file {path!r} conflicts with an existing task resource mode")
            continue
        worker.append(resource)
        existing[path] = resource
    groups = ResourceGroups(
        all=task.resources.all,
        worker=tuple(worker),
        oracle=task.resources.oracle,
        verifier=task.resources.verifier,
    )
    return task.model_copy(update={"resources": groups})


def apply_inline_environment_files(
    task: TaskSpec,
    value: str | Mapping[str, str] | None,
    *,
    workdir: str | None = None,
) -> TaskSpec:
    """Attach a task's inline environment files under its working directory."""
    directory = task.environment_requirements.working_directory if workdir is None else workdir
    return with_environment_resources(task, inline_environment_file_resources(value, directory))
