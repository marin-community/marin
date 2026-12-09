# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate task output selections before capture and grader staging."""

from collections.abc import Mapping
from pathlib import PurePosixPath

from shellbox.machine import Command, Machine
from shellbox.transfer import DownloadRejected, download_files

from taskcompendium.models import normalized_absolute_path, validate_output_paths

MAX_OUTPUT_FILES = 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024


def selected_output_files(paths: tuple[str, ...], files: Mapping[str, bytes]) -> dict[str, bytes]:
    """Select declared files and descendants, validating evidence before staging it."""
    validate_output_paths(paths)
    roots = tuple(PurePosixPath(path) for path in paths)
    selected = {}
    total = 0
    for path, data in files.items():
        candidate = PurePosixPath(path)
        if not any(candidate.is_relative_to(root) for root in roots):
            continue
        normalized_absolute_path(path)
        validate_output_paths((path,))
        selected[path] = data
        total += len(data)
        if len(selected) > MAX_OUTPUT_FILES or total > MAX_OUTPUT_BYTES:
            raise RuntimeError("Output capture exceeds its file or byte budget")
    return selected


async def _resolved_output(machine: Machine, path: str, timeout: float | None) -> str:
    """The file or directory a declared output path leads to, following the agent's symlinks.

    The machine's execution user resolves and reads it, so a link reaches nothing the agent could not read itself. A
    link to anything other than a file or directory rejects the output.
    """
    result = await machine.run(
        Command(
            (
                "sh",
                "-c",
                '[ -e "$1" ] || [ -L "$1" ] || exit 0; target=$(readlink -f -- "$1") || exit 4; '
                '[ -f "$target" ] || [ -d "$target" ] || exit 4; printf %s "$target"',
                "resolve-output",
                path,
            ),
            timeout=timeout,
        )
    )
    if result.exit_code == 4:
        raise DownloadRejected(f"{path} does not lead to a regular file or directory")
    if result.exit_code != 0 or result.stdout_truncated:
        raise RuntimeError(f"Cannot resolve output path {path}: {result.stderr.decode(errors='replace')[-2000:]}")
    return result.stdout.decode() or path


async def captured_output_files(
    machine: Machine, paths: tuple[str, ...], *, timeout: float | None, limit_bytes: int
) -> dict[str, bytes]:
    """Capture declared output files and directories without private grading resources.

    A declared path that is a symlink is captured from its target, under the declared path.
    """
    validate_output_paths(paths)
    files: dict[str, bytes] = {}
    for path in paths:
        resolved = await _resolved_output(machine, path, timeout)
        downloaded = await download_files(
            machine,
            (resolved,),
            timeout=timeout,
            max_files=MAX_OUTPUT_FILES,
            max_bytes=MAX_OUTPUT_BYTES,
            max_file_bytes=limit_bytes,
        )
        for name, data in downloaded.items():
            files[path + name.removeprefix(resolved)] = data
    selected = selected_output_files(paths, files)
    if selected != files:
        raise ValueError("Downloaded files fall outside the declared output paths")
    return selected
