# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Configure the ordered factories available to a Shellbox worker."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rigging.secrets import require_secret

from shellbox.backends.daytona import SNAPSHOT_IMAGE_BUILD
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.gvisor.machine import GvisorMachineFactory
from shellbox.backends.local.machine import LocalImageMode, LocalMachineFactory
from shellbox.backends.qemu.image import QemuAssets
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import Backend
from shellbox.task import MachineFactory

DAYTONA_API_KEY = "DAYTONA_API_KEY"
# The Daytona SDK uploads an image's build files to Daytona's build-context bucket, which it addresses through the
# regional S3 endpoint, before it asks Daytona to build the image.
DAYTONA_EGRESS = ("app.daytona.io", "*.app.daytona.io", "s3.us-east-1.amazonaws.com:443")


class _DaytonaOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key_env: str | None = None
    ttl_minutes: int | None = None
    image_build: str = SNAPSHOT_IMAGE_BUILD
    client_factory: Callable[[], object] | None = None
    create_timeout: float | None = None
    output_collection_timeout: float | None = None
    network_policy: dict[str, str] | None = None

    def credential_name(self) -> str | None:
        """Return the secret name, or None when a client factory supplies the connection."""
        if "client_factory" in self.model_fields_set:
            return None
        if not self.api_key_env:
            raise ValueError("A Daytona deployment requires an explicit api_key_env")
        return self.api_key_env


class _LocalOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cgroup_parent: Path | None = None
    bwrap: Path | None = None
    umoci: Path = Path("umoci")
    image_cache: Path | None = None
    authfile: Path | None = None
    policy: Path | None = None
    max_idle_cgroups: int = 0
    ttl: float | None = None
    image_mode: LocalImageMode = LocalImageMode.HOST_AND_OCI


class _ShellSimOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pypi_catalog: str | None = None
    context: object | None = None
    cpu: int | None = None
    disk: int | None = None
    output: int | None = None


class _IrisOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster: str | None = None
    controller_url: str | None = None
    scheduling_timeout: int | None = None
    job_ttl: int | None = None


class _QemuOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acceleration: str = "auto"
    assets: QemuAssets | None = None
    bundle_cache: Path | None = None
    image_cache: Path | None = None
    authfile: Path | None = None
    policy: Path | None = None


def _local(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    return LocalMachineFactory(**_LocalOptions.model_validate(options).model_dump(exclude_unset=True))


def _docker(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    if options:
        raise ValueError("Docker deployment options must be empty")
    return DockerMachineFactory()


def _shellsim(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    return ShellSimMachineFactory(**_ShellSimOptions.model_validate(options).model_dump(exclude_none=True))


def _gvisor(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    if options:
        raise ValueError("gVisor deployment options must be empty")
    return GvisorMachineFactory()


def _iris(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    from shellbox.backends.iris.machine import IrisMachineFactory  # noqa: PLC0415

    return IrisMachineFactory(**_IrisOptions.model_validate(options).model_dump(exclude_none=True))


def _qemu(options: Mapping[str, object], _read: Callable[[str], str]) -> MachineFactory:
    from shellbox.backends.qemu.machine import QemuMachineFactory  # noqa: PLC0415

    settings = _QemuOptions.model_validate(options)
    arguments = settings.model_dump(exclude={"assets"})
    return QemuMachineFactory(assets=settings.assets, **arguments)


def _daytona(options: Mapping[str, object], read: Callable[[str], str]) -> MachineFactory:
    from daytona import AsyncDaytona  # noqa: PLC0415

    from shellbox.backends.daytona.machine import (  # noqa: PLC0415
        DEFAULT_SANDBOX_TTL_MINUTES,
        DaytonaImageBuild,
        DaytonaMachineFactory,
        DaytonaNetworkPolicy,
    )

    settings = _DaytonaOptions.model_validate(options)
    credential = settings.credential_name()

    @cache
    def connect(key_env: str) -> Callable[[], object]:
        return DaytonaConnection(api_key=read(key_env)).client_factory()

    client_factory = settings.client_factory if credential is None else lambda: connect(credential)()
    return DaytonaMachineFactory(
        client_factory=cast(Callable[[], AsyncDaytona] | None, client_factory),
        image_build=DaytonaImageBuild(settings.image_build),
        ttl_minutes=DEFAULT_SANDBOX_TTL_MINUTES if settings.ttl_minutes is None else settings.ttl_minutes,
        network_policy=(
            DaytonaNetworkPolicy.from_config(settings.network_policy) if settings.network_policy is not None else None
        ),
        **settings.model_dump(include={"create_timeout", "output_collection_timeout"}, exclude_none=True),
    )


def _daytona_secrets(options: Mapping[str, object]) -> tuple[str, ...]:
    credential = _DaytonaOptions.model_validate(options).credential_name()
    return () if credential is None else (credential,)


@dataclass(frozen=True)
class _Backend:
    factory: Callable[[Mapping[str, object], Callable[[str], str]], MachineFactory]
    extras: tuple[str, ...] = ()
    egress: tuple[str, ...] = ()
    credentials: Callable[[Mapping[str, object]], tuple[str, ...]] = lambda _options: ()


_BACKENDS = MappingProxyType(
    {
        Backend.LOCAL: _Backend(_local),
        Backend.DOCKER: _Backend(_docker),
        Backend.GVISOR: _Backend(_gvisor),
        Backend.IRIS: _Backend(_iris, extras=("iris",)),
        Backend.QEMU: _Backend(_qemu, extras=("qemu",)),
        Backend.SHELLSIM: _Backend(_shellsim, extras=("shellsim",)),
        Backend.DAYTONA: _Backend(
            _daytona,
            extras=("daytona",),
            egress=DAYTONA_EGRESS,
            credentials=_daytona_secrets,
        ),
    }
)


class ShellboxConfig(BaseModel):
    """Enabled backends in dispatch order and their optional settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order: tuple[Backend, ...] = ()
    options: dict[Backend, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_backends(self) -> "ShellboxConfig":
        if len(set(self.order)) != len(self.order):
            raise ValueError("Shellbox backends must appear only once in the deployment order")
        if unused := self.options.keys() - set(self.order):
            raise ValueError(f"Shellbox options have no backend in the deployment order: {sorted(unused)}")
        return self

    def _configured_backends(self) -> Iterator[tuple[_Backend, Mapping[str, Any]]]:
        for name in self.order:
            yield _BACKENDS[name], self.options.get(name, {})

    def context(
        self, read_secret: Callable[[str], str] = require_secret, *, cleanup_timeout: float | None = None
    ) -> ShellboxContext:
        """Build a worker context without reading provider credentials or starting a machine."""
        return ShellboxContext(
            (backend.factory(settings, read_secret) for backend, settings in self._configured_backends()),
            cleanup_timeout=cleanup_timeout,
        )

    def credentials(self) -> tuple[str, ...]:
        """Return the secret names the worker can read during allocation."""
        return tuple(
            dict.fromkeys(
                name for backend, settings in self._configured_backends() for name in backend.credentials(settings)
            )
        )

    def daytona_snapshot_credential(self) -> str | None:
        """Return the name of the secret used for snapshot provisioning."""
        if Backend.DAYTONA not in self.order:
            return None
        options = _DaytonaOptions.model_validate(self.options.get(Backend.DAYTONA, {}))
        if options.image_build == SNAPSHOT_IMAGE_BUILD:
            return options.credential_name()
        return None

    def extras(self) -> tuple[str, ...]:
        """Return the Shellbox package extras needed by this deployment."""
        return tuple(dict.fromkeys(extra for backend, _ in self._configured_backends() for extra in backend.extras))

    def egress(self) -> tuple[str, ...]:
        """Return the network egress domains the worker needs to reach providers."""
        return tuple(dict.fromkeys(domain for backend, _ in self._configured_backends() for domain in backend.egress))
