# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Whether a pool row's setup files land where its Dockerfile copies from.

The pool's inlining pass kept each source's Hugging Face directory layout, so a row can carry setup files
keyed ``environment/task_file/...`` while its Dockerfile copies ``COPY task_file/ ...``. Shellbox stages
exactly the keys it is given, so the provider's build fails with
``Path does not exist: /tmp/task-build-*/task_file/`` before any agent runs, and no amount of retrying
fixes it. A row that names an image, keeps its context as an external reference, or copies everything
(``COPY .``) has no such problem.
"""

import json
import re
from collections.abc import Mapping

COPY = re.compile(r"(?i)^\s*(?:COPY|ADD)\s+(?:--\S+\s+)*(.+)$")


def dockerfile_of(environment: str | None) -> str:
    """The Dockerfile text an environment carries, or empty when it names a built image."""
    text = (environment or "").strip()
    if not text:
        return ""
    if text.startswith("{"):
        document = json.loads(text)
        return document.get("dockerfile") or ""
    return text


def copy_sources(dockerfile: str) -> list[str]:
    """The build-context paths a Dockerfile copies from, with flags and ``--from`` stages removed."""
    sources = []
    for line in dockerfile.splitlines():
        match = COPY.match(line)
        if not match:
            continue
        arguments = [argument for argument in match.group(1).split() if not argument.startswith("--")]
        if len(arguments) < 2:
            continue
        sources.append(arguments[0])
    return sources


def inline_paths(environment_files: str | None) -> Mapping[str, str] | None:
    """A row's inline setup map, or None when the row keeps an external reference instead."""
    text = (environment_files or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def stages_its_context(environment: str | None, environment_files: str | None) -> bool:
    """Whether the row's build context holds every path its Dockerfile copies from."""
    files = inline_paths(environment_files)
    if files is None:
        return False
    dockerfile = dockerfile_of(environment)
    if not dockerfile:
        return True
    relative = [path for path in files if not path.startswith("/")]
    if not relative:
        return not copy_sources(dockerfile)
    for source in copy_sources(dockerfile):
        if source == "." or source.endswith("/."):
            return True
        root = source.rstrip("/")
        if any(path == root or path.startswith(f"{root}/") for path in relative):
            continue
        return False
    return True
