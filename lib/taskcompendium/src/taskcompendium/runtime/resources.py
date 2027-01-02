# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and read the files a task stages into its machines."""

import base64
from collections.abc import Iterable
from pathlib import Path

from shellbox.image import InlineFile, TaskResource
from shellbox.image import resource_bytes as source_bytes


def inline_resource(path: str, data: bytes) -> TaskResource:
    """Build an inline resource at a relative workspace path."""
    return TaskResource(path=path, source=InlineFile(content_base64=base64.b64encode(data).decode("ascii")))


def resource_bytes(resource: TaskResource) -> bytes:
    """The resource's bytes, read from object storage when the row references them there."""
    return source_bytes(resource.source)


def write_resources(resources: Iterable[TaskResource], root: Path) -> None:
    """Write each resource below ``root`` at its relative path, with its mode."""
    for resource in resources:
        path = root / resource.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(resource))
        if resource.mode is not None:
            path.chmod(int(resource.mode, 8))
