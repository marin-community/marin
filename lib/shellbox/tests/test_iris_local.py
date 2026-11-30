# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The iris-local factory serves LOCAL machines locally, then from spawned Iris tasks."""

import asyncio

import pytest
from shellbox.backends.iris_local import machine as iris_local_machine
from shellbox.backends.iris_local.machine import IrisLocalMachineFactory, IrisLocalSettings
from shellbox.image import RegistryImage
from shellbox.machine import Backend, Command, CommandSemantics, MachineSpec, NetworkPolicy, PackageSpec

MIRROR = ("registry.example/task@sha256:" + "0" * 64, "s3://bucket/us-east-08a/task")


class FakeMachine:
    def __init__(self, name: str, closed: list[str]):
        self.name = name
        self.closed = closed

    async def run(self, command: Command):
        raise AssertionError("Fake machines do not run commands")

    async def close(self) -> None:
        self.closed.append(self.name)


class FakeLocalFactory:
    """Stand in for the in-process bubblewrap factory, recording its machines."""

    def __init__(self):
        self.created = 0
        self.closed = False
        self.closed_machines: list[str] = []
        self.backend = Backend.LOCAL

    def check_environment(self, requirements, spec) -> None:
        pass

    async def create(self, spec) -> FakeMachine:
        self.created += 1
        return FakeMachine(f"local-{self.created}", self.closed_machines)

    async def close(self) -> None:
        self.closed = True
        self.live = 0


class FakeRemoteFactory:
    """Stand in for a spawned task's machine-service client factory."""

    backend = Backend.LOCAL

    def __init__(self, name: str, jobs: dict):
        self.name = name
        self.jobs = jobs
        self.created = 0
        self.closed = False
        self.live = 0

    def check_environment(self, requirements, spec) -> None:
        pass

    async def create(self, spec) -> FakeMachine:
        self.created += 1
        self.live += 1
        return FakeMachine(f"{self.name}-{self.created}", self.jobs.setdefault("closed_machines", []))

    def usage(self):
        return type("U", (), {"machines": self.live})()

    async def close(self) -> None:
        self.closed = True
        self.live = 0


class FakeJob:
    def __init__(self, name: str, cancelled: list[str]):
        self.name = name
        self.cancelled = cancelled

    def cancel(self) -> None:
        self.cancelled.append(self.name)


class FakeEndpoint:
    url = "http://controller.invalid"
    credentials = None


@pytest.fixture
def fake_iris(monkeypatch):
    """Fake the spawned-task plumbing: controller, client, submit and endpoint discovery."""
    state = {"cancelled": [], "closed_machines": [], "jobs": [], "remotes": []}

    def fake_wait(local_name, settings):
        remote = FakeRemoteFactory(f"task-{len(state['jobs'])}", state)
        state["remotes"].append(remote)
        return remote

    monkeypatch.setattr(iris_local_machine, "connect_controller", lambda **_: FakeEndpoint())

    class FakeIrisClient:
        @staticmethod
        def remote(*args, **kwargs):
            return FakeIrisClient()

        @staticmethod
        def submit(**kwargs):
            job = FakeJob(kwargs["name"], state["cancelled"])
            state["jobs"].append(job)
            return job

    monkeypatch.setattr(iris_local_machine, "IrisClient", FakeIrisClient)
    monkeypatch.setattr(iris_local_machine, "_wait_for_remote", fake_wait)
    return state


@pytest.fixture
def settings() -> IrisLocalSettings:
    return IrisLocalSettings(
        local={"region": "us-east-08a", "image_mirrors": [{"image": MIRROR[0], "uri": MIRROR[1]}]},
        local_machines=2,
        task_machines=4,
        max_tasks=2,
    )


def spec() -> MachineSpec:
    return MachineSpec(PackageSpec())


def test_admission_rejects_unmirrored_images_and_open_network(settings):
    factory = IrisLocalMachineFactory(settings)
    requirements = type(
        "R", (), {"command_semantics": CommandSemantics.LINUX_PROCESS, "capabilities": (), "docker_image": MIRROR[0]}
    )()
    image_spec = MachineSpec(RegistryImage(MIRROR[0]))
    factory.check_environment(requirements, image_spec)
    with pytest.raises(Exception, match="regional image mirrors"):
        factory.check_environment(
            type(
                "R",
                (),
                {
                    "command_semantics": CommandSemantics.LINUX_PROCESS,
                    "capabilities": (),
                    "docker_image": "unmirrored@x",
                },
            )(),
            MachineSpec(RegistryImage("unmirrored@x")),
        )
    with pytest.raises(Exception, match="denied sandbox network"):
        factory.check_environment(
            type(
                "R", (), {"command_semantics": CommandSemantics.LINUX_PROCESS, "capabilities": (), "docker_image": None}
            )(),
            MachineSpec(PackageSpec(), network=NetworkPolicy.ALLOW),
        )


def test_local_budget_serves_then_spawns(monkeypatch, fake_iris, settings):
    local = FakeLocalFactory()
    monkeypatch.setattr(IrisLocalMachineFactory, "_process_eligible", lambda self, settings: True)
    monkeypatch.setattr(iris_local_machine, "local_machine_factory", lambda local_settings: local)

    factory = IrisLocalMachineFactory(settings)

    async def run():
        first = await factory.create(spec())
        second = await factory.create(spec())
        assert local.created == 2
        third = await factory.create(spec())
        assert fake_iris["jobs"] and fake_iris["remotes"][0].created == 1
        await first.close()
        await second.close()
        await third.close()
        await factory.close()
        assert local.closed is True
        assert local.closed_machines == ["local-1", "local-2"]
        assert fake_iris["remotes"][0].closed is True
        assert fake_iris["cancelled"] == [fake_iris["jobs"][0].name]
        assert factory._spawned == {}

    asyncio.run(run())


def test_ineligible_process_skips_the_local_path(monkeypatch, fake_iris, settings):
    monkeypatch.setattr(IrisLocalMachineFactory, "_process_eligible", lambda self, settings: False)
    factory = IrisLocalMachineFactory(settings)
    assert factory._local is None

    async def run():
        machine = await factory.create(spec())
        assert fake_iris["remotes"][0].created == 1
        await machine.close()
        await factory.close()
        assert fake_iris["cancelled"] == [fake_iris["jobs"][0].name]

    asyncio.run(run())


def test_close_is_idempotent(monkeypatch, fake_iris, settings):
    monkeypatch.setattr(IrisLocalMachineFactory, "_process_eligible", lambda self, settings: False)
    factory = IrisLocalMachineFactory(settings)

    async def run():
        machine = await factory.create(spec())
        await machine.close()
        await factory.close()
        await factory.close()

    asyncio.run(run())
    assert fake_iris["cancelled"] == [fake_iris["jobs"][0].name]


def test_failed_spawn_cancels_the_job(monkeypatch, fake_iris, settings):
    """A spawn whose wait fails must cancel its job; close() can never see it."""
    monkeypatch.setattr(IrisLocalMachineFactory, "_process_eligible", lambda self, settings: False)
    factory = IrisLocalMachineFactory(settings)

    def failing_wait(local_name, settings):
        raise TimeoutError("Spawned LOCAL service did not register")

    monkeypatch.setattr(iris_local_machine, "_wait_for_remote", failing_wait)

    async def run():
        with pytest.raises(TimeoutError):
            await factory.create(spec())

    asyncio.run(run())
    assert fake_iris["cancelled"] == [fake_iris["jobs"][0].name]
    assert factory._spawned == {}
