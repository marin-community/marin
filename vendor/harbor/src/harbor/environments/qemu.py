# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harbor adapter for the QEMU machine backend."""

import asyncio
from contextlib import AsyncExitStack
import hashlib
import json
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import cast

from harbor.environments.base import (
    BaseEnvironment,
    ExecResult,
)
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.execution import execute_shellbox_command
from harbor.models.environment_type import EnvironmentType

from shellbox.backends.qemu.bundle import IMAGE_METADATA_FILE, IMAGE_REFERENCE_KEY
from shellbox.backends.qemu.image import QemuAssets, load_qemu_bundle
from shellbox.backends.qemu.machine import Acceleration, QemuMachine
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend
from shellbox.machine import (
    MachineSpec,
    ShellSession,
)
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend
from shellbox.machine import NetworkPolicy as MachineNetworkPolicy


class NetworkPolicy(StrEnum):
    REQUIRE_OFFLINE_TASK = "require-offline-task"
    DENY = "deny"


class QemuEnvironment(BaseEnvironment):
    """Run Harbor commands in one QEMU guest per trial."""

    def __init__(
        self,
        *args,
        guest_bundle: str | None = None,
        image_cache: str | None = None,
        qemu_assets: dict[str, str | int] | None = None,
        registry_authfile: str | None = None,
        signature_policy: str | None = None,
        network_policy: NetworkPolicy = NetworkPolicy.REQUIRE_OFFLINE_TASK,
        guest_memory_mb: int = 512,
        acceleration: Acceleration = Acceleration.AUTO,
        **kwargs,
    ):
        self.guest_bundle = (
            Path(guest_bundle).resolve() if guest_bundle is not None else None
        )
        self.image_cache = (
            Path(image_cache).resolve() if image_cache is not None else None
        )
        self.qemu_assets = qemu_assets
        self.registry_authfile = (
            Path(registry_authfile).resolve() if registry_authfile is not None else None
        )
        self.signature_policy = (
            Path(signature_policy).resolve() if signature_policy is not None else None
        )
        self.network_policy = NetworkPolicy(network_policy)
        self.guest_memory_mb = guest_memory_mb
        self.acceleration = Acceleration(acceleration)
        self.machine: QemuMachine | None = None
        self._lifetime = AsyncExitStack()
        self._source: RegistryImage | DockerfileSource | None = None
        metadata_path = (
            self.guest_bundle / IMAGE_METADATA_FILE
            if self.guest_bundle is not None
            else None
        )
        self._image_metadata = (
            json.loads(metadata_path.read_text())
            if metadata_path is not None and metadata_path.is_file()
            else {}
        )
        super().__init__(*args, **kwargs)

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.QEMU

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(disable_internet=True)

    def _validate_definition(self):
        if (
            self.task_env_config.allow_internet
            and self.network_policy is NetworkPolicy.REQUIRE_OFFLINE_TASK
        ):
            raise ValueError(
                "QEMU guest has no network; set network_policy='deny' to run this task offline"
            )
        if any(
            (self.environment_dir / name).exists()
            for name in ("docker-compose.yaml", "docker-compose.yml")
        ):
            raise ValueError("QEMU prototype does not support Compose tasks")
        dockerfile = self.environment_dir / "Dockerfile"
        image_reference = self.task_env_config.docker_image
        if self.guest_bundle is None:
            if dockerfile.exists() and image_reference is not None:
                raise ValueError(
                    "QEMU task cannot specify both a Dockerfile and docker_image"
                )
            if dockerfile.exists():
                self._source = DockerfileSource(self.environment_dir, dockerfile)
            elif image_reference is not None:
                self._source = RegistryImage(image_reference)
            else:
                raise ValueError(
                    "QEMU task needs a Dockerfile, docker_image, or guest_bundle"
                )
            if self.image_cache is None or self.qemu_assets is None:
                raise ValueError(
                    "QEMU image preparation requires image_cache and qemu_assets"
                )
            return
        self._validate_image_metadata(self._image_metadata)

    def _validate_image_metadata(self, metadata: dict) -> None:
        dockerfile = self.environment_dir / "Dockerfile"
        if dockerfile.exists():
            digest = hashlib.sha256(dockerfile.read_bytes()).hexdigest()
            if metadata.get("dockerfile_sha256") != digest:
                raise ValueError(
                    "Prebuilt OCI bundle does not match the task Dockerfile"
                )
        image_reference = self.task_env_config.docker_image
        if (
            image_reference is not None
            and metadata.get(IMAGE_REFERENCE_KEY) != image_reference
        ):
            raise ValueError(
                "Prebuilt OCI bundle does not match the task image reference"
            )

    async def start(
        self, force_build: bool, *, service_tasks: asyncio.TaskGroup
    ) -> None:
        if force_build and self.guest_bundle is not None:
            raise ValueError(
                "QEMU guest bundles are prebuilt; force_build is unsupported"
            )
        assets = None
        if self.qemu_assets is not None:
            config = self.qemu_assets
            assets = QemuAssets(
                qemu=Path(str(config["qemu"])),
                kernel=Path(str(config["kernel"])),
                busybox=Path(str(config["busybox"])),
                firmware=Path(str(config["firmware"])),
                libraries=Path(str(config["libraries"])),
                umoci=Path(str(config["umoci"])),
                disk_size_mb=int(config["disk_size_mb"]),
                runtime_id=str(config["runtime_id"]),
            )
        if self.guest_bundle is None:
            assert self._source is not None
            source = self._source
        else:
            source = load_qemu_bundle(self.guest_bundle)
        spec = MachineSpec(
            source=source,
            workdir=self.task_env_config.workdir
            or self._image_metadata.get("cwd")
            or ("/workspace" if self.guest_bundle is not None else ""),
            memory_mb=self.guest_memory_mb,
            network=MachineNetworkPolicy.DENY,
        )
        deployment = ShellboxConfig(
            order=(Backend.QEMU,),
            options={
                Backend.QEMU: {
                    "acceleration": self.acceleration,
                    "assets": asdict(assets) if assets is not None else None,
                    "image_cache": self.image_cache / "oci" if self.image_cache is not None else None,
                    "bundle_cache": self.image_cache / "bundles" if self.image_cache is not None else None,
                    "authfile": self.registry_authfile,
                    "policy": self.signature_policy,
                }
            },
        )
        async with AsyncExitStack() as startup:
            machines = await startup.enter_async_context(deployment.context())
            machine = await startup.enter_async_context(machines.allocate_machine(spec))
            self.machine = cast(QemuMachine, machine)
            self._lifetime = startup.pop_all()
        try:
            self._validate_image_metadata(self.machine.metadata)
            self.logger.info("QEMU accelerator: %s", self.machine.active_acceleration)
            await self._upload_environment_dir_after_start()
        except BaseException:
            await self.stop(True)
            raise

    async def stop(self, delete: bool):
        try:
            await self._lifetime.aclose()
        finally:
            self.machine = None

    async def open_bash_session(self) -> ShellSession:
        """Open the agent's persistent Bash without affecting verifier commands."""
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        return await self.machine.open_shell()

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if user not in (None, "root", 0):
            raise ValueError("QEMU prototype supports only the root user")
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        return await execute_shellbox_command(
            self.machine,
            command,
            cwd=cwd,
            env=self._merge_env(env) or {},
            timeout_sec=timeout_sec,
            user=None,
        )

    async def upload_file(self, source_path: Path | str, target_path: str):
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        await self.machine.upload(Path(source_path), target_path)

    async def download_file(self, source_path: str, target_path: Path | str):
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        await self.machine.download(source_path, Path(target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str):
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        await self.machine.upload(Path(source_dir), target_dir)

    async def download_dir(self, source_dir: str, target_dir: Path | str):
        if self.machine is None:
            raise RuntimeError("QEMU environment is not running")
        await self.machine.download(source_dir, Path(target_dir))
