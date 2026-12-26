# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate Daytona machine requests before opening a provider connection."""

import base64
import re

from shellbox.image import DOCKERFILE, DockerBuildContext, DockerfileSource, RegistryImage
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    UnsupportedMachineSpec,
    matches_execution_requirements,
)

ROOT_COMMAND_USERS = frozenset({"root", "0", "0:0"})
UNSUPPORTED_USER_GROUP = "Daytona does not support execution users with an explicit group"


def daytona_source(spec: MachineSpec) -> DockerfileSource | DockerBuildContext | RegistryImage:
    """Return the image input accepted by Daytona's execution contract."""
    source = spec.source
    if not isinstance(source, DockerfileSource | DockerBuildContext | RegistryImage):
        raise UnsupportedMachineSpec("Daytona requires a registry image or Docker build context")
    user = spec.required_command_user
    if user is not None and user not in ROOT_COMMAND_USERS and ":" in user:
        raise UnsupportedMachineSpec(UNSUPPORTED_USER_GROUP)
    return source


def validate_source(
    source: RegistryImage | DockerfileSource,
) -> RegistryImage | DockerfileSource:
    """Reject Daytona build inputs the provider cannot use."""
    if isinstance(source, RegistryImage):
        return source
    source = DockerfileSource(source.context.resolve(), source.dockerfile.resolve())
    if source.dockerfile.parent != source.context:
        raise UnsupportedMachineSpec("Daytona requires the Dockerfile at the build context root")
    validate_dockerfile(source.dockerfile.read_text())
    return source


def validate_dockerfile(contents: str) -> None:
    """Require a prebuilt image for Dockerfiles that use ADD."""
    if re.search(
        r"^\s*ADD(?:\s|$)",
        contents,
        re.IGNORECASE | re.MULTILINE,
    ):
        raise UnsupportedMachineSpec("Daytona Dockerfiles with ADD require a prebuilt registry image")


def matches_daytona(spec: MachineSpec, *, block_network: bool = False) -> bool:
    """Check a machine against Daytona's source, capability and network requirements."""
    try:
        source = daytona_source(spec)
        if (block_network or spec.network is not NetworkPolicy.ALLOW) and MachineCapability.NETWORK in spec.capabilities:
            return False
        if isinstance(source, DockerBuildContext):
            dockerfile = next(resource for resource in source.files if resource.path == DOCKERFILE)
            validate_dockerfile(base64.b64decode(dockerfile.source.content_base64).decode())
        elif isinstance(source, DockerfileSource):
            validate_source(source)
    except UnsupportedMachineSpec:
        return False
    reference = source.reference if isinstance(source, RegistryImage) else None
    return matches_execution_requirements(
        spec,
        capabilities=LINUX_PROCESS_CAPABILITIES
        | MachineCapability.CUSTOM_USER
        | MachineCapability.ISOLATED_LOOPBACK
        | MachineCapability.NETWORK_CUTOFF,
        image_reference=reference,
        backend=Backend.DAYTONA,
    )
