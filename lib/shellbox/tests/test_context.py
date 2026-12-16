# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deployment shutdown retains ownership of late machine starts."""

import asyncio
from dataclasses import replace

import pytest
from shellbox.backends.docker.machine import DockerMachine, DockerMachineFactory
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.image import RegistryImage
from shellbox.machine import (
    Backend,
    CommandSemantics,
    DockerImage,
    HostImage,
    MachineCapability,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
)
from shellbox.requirements import MachineRequirements, MachineRuntimeSpec, machine_spec


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["started", "startup_failed"])
@pytest.mark.parametrize("managed", [False, True], ids=["caller_owned", "context_managed"])
async def test_context_drains_a_machine_start_that_finishes_after_cancellation(fails, managed):
    started = asyncio.Event()
    finish_start = asyncio.Event()
    close_count = 0

    class LateMachine(DockerMachine):
        async def close(self) -> None:
            nonlocal close_count
            close_count += 1

    class Factory(DockerMachineFactory):
        async def create(self, spec: MachineSpec) -> LateMachine:
            started.set()
            await finish_start.wait()
            if fails:
                raise RuntimeError("Provider could not start a machine")
            return LateMachine("fixture", spec)

    context = ShellboxContext((Factory(),))
    request = MachineSpec(DockerImage("fixture"))

    async def run() -> None:
        if managed:
            async with context.allocate_machine(request):
                pytest.fail("A cancelled startup must not hand a machine to the caller")
        else:
            machine = await context.create_machine(request)
            await machine.close()
            pytest.fail("A cancelled startup must not hand a machine to the caller")

    async with context:
        attempt = asyncio.create_task(run())
        await started.wait()
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        try:
            with pytest.raises(TimeoutError):
                await context.close(timeout=0)
        finally:
            finish_start.set()

    assert close_count == (0 if fails else 1)


@pytest.mark.asyncio
async def test_host_only_deployment_refuses_an_oci_image_without_trying_to_fetch_it(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    spec = MachineSpec(RegistryImage(f"example.invalid/repo/image@sha256:{'1' * 64}"))
    ShellboxConfig(order=(Backend.LOCAL,)).context().check(spec)
    config = ShellboxConfig(order=(Backend.LOCAL,), options={Backend.LOCAL: {"image_mode": "host_only"}})
    async with config.context() as deployment:
        with pytest.raises(UnsupportedMachineSpec):
            deployment.check(spec)
        with pytest.raises(UnsupportedMachineSpec):
            async with deployment.allocate_machine(spec):
                pytest.fail("A host-only worker must not start an OCI image")


def test_offline_backend_cannot_satisfy_an_explicit_network_requirement():
    deployment = ShellboxConfig(order=(Backend.SHELLSIM,)).context()
    requirements = MachineRequirements(package_spec=PackageSpec(), command_semantics=CommandSemantics.SHELL_SIMULATOR)
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        startup_timeout=None,
        cleanup_timeout=None,
    )
    deployment.check(machine_spec(requirements, runtime))
    spec = machine_spec(requirements.model_copy(update={"network": NetworkPolicy.ALLOW}), runtime)
    with pytest.raises(UnsupportedMachineSpec):
        deployment.check(spec)


def test_local_relay_requires_a_private_network_namespace():
    deployment = ShellboxConfig(order=(Backend.LOCAL,)).context()
    spec = MachineSpec(HostImage(), capabilities=MachineCapability.ISOLATED_LOOPBACK)
    deployment.check(spec)
    with pytest.raises(UnsupportedMachineSpec):
        deployment.check(replace(spec, network=NetworkPolicy.ALLOW))


@pytest.mark.asyncio
async def test_a_failed_close_does_not_remain_registered_in_the_deployment():
    class Machine(DockerMachine):
        async def close(self) -> None:
            raise RuntimeError("close failed")

    class Factory(DockerMachineFactory):
        async def create(self, spec: MachineSpec) -> Machine:
            return Machine("fixture", spec)

    async with ShellboxContext((Factory(),)) as deployment:
        with pytest.raises(RuntimeError, match="close failed"):
            async with deployment.allocate_machine(MachineSpec(DockerImage("fixture"))):
                pass


IMAGE_REQUIREMENTS = MachineRequirements(
    docker_image="fixture@sha256:" + "a" * 64, command_semantics=CommandSemantics.LINUX_PROCESS
)


def test_offline_after_setup_is_left_out_of_requirements_that_do_not_ask_for_it():
    assert "offline_after_setup" not in IMAGE_REQUIREMENTS.model_dump()
    assert machine_spec(IMAGE_REQUIREMENTS).offline_after_setup is False


def test_offline_after_setup_requests_an_online_machine_that_can_cut_its_network():
    requirements = MachineRequirements(
        **IMAGE_REQUIREMENTS.model_dump(), network=NetworkPolicy.ALLOW, offline_after_setup=True
    )
    spec = machine_spec(requirements)
    assert spec.network is NetworkPolicy.ALLOW
    assert spec.offline_after_setup
    assert MachineCapability.NETWORK | MachineCapability.NETWORK_CUTOFF in spec.capabilities
    # Docker cannot cut a running container's network, so the request never falls back to it.
    assert not DockerMachineFactory().matches(spec)
