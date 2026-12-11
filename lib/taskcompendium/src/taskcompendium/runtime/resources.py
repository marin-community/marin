# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build inline task resources."""

import base64
from collections.abc import Iterable
from pathlib import Path

from shellbox.image import InlineFile, TaskResource


def inline_resource(path: str, data: bytes) -> TaskResource:
    """Build an inline resource at a relative workspace path."""
    return TaskResource(path=path, source=InlineFile(content_base64=base64.b64encode(data).decode("ascii")))


def resource_bytes(resource: TaskResource) -> bytes:
    """Decode a validated inline resource."""
    return base64.b64decode(resource.source.content_base64, validate=True)


def write_resources(resources: Iterable[TaskResource], root: Path) -> None:
    """Write each resource below ``root`` at its relative path, with its mode."""
    for resource in resources:
        path = root / resource.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(resource))
        if resource.mode is not None:
            path.chmod(int(resource.mode, 8))
