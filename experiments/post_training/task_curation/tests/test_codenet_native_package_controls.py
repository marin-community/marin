# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The codenet native-package control route, against the real post-repair row bytes."""


import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from shellbox.backends.daytona.machine import MachineTerminated
from shellbox.machine import Command
from taskcompendium.pipeline.models import RawRow, Source

import experiments.post_training.task_curation.ingest_stages.backend as backend
from experiments.post_training.task_curation.datasets.tasktrove.codenet_case_regeneration_repair import convert
from experiments.post_training.task_curation.ingest_stages.backend import (
    native_package_control_checks,
    native_package_verifier,
)

RELEASE_REPO = "open-athena/task-trove-laion-exp-rpt-codenet-python-v4-36a8f53c-taskcompendium-20261112"
RELEASE_REVISION = "339b44af844aa0742706a9f8ab8a4d6a145f36f0"


@pytest.fixture(scope="module")
def repaired_task():
    """The real first pinned row through the repair binding: the post-repair TaskSpec."""
    file_path = hf_hub_download(
        repo_id=RELEASE_REPO, repo_type="dataset", filename="tasks.parquet", revision=RELEASE_REVISION
    )
    row = RawRow(
        pq.read_table(file_path).slice(0, 1).to_pylist()[0]["path"],
        Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="tasks.parquet:0", importer_revision="repair"),
        pq.read_table(file_path).slice(0, 1).to_pylist()[0],
    )
    result = convert(
        row, __import__("taskcompendium.pipeline.inputs", fromlist=["ConversionContext"]).ConversionContext({}, None)
    )
    assert not hasattr(result, "kind"), "the first pinned row must convert (24 sealed cases)"
    return result.task


class FakeMachine:
    """Records staged resources and scripts; emits the scripted exit/stdout per run."""

    def __init__(self, rewards):
        self.rewards = list(rewards)
        self.staged = []
        self.scripts = []

    async def upload(self, archive, target):
        self.staged.append(archive)

    async def run(self, command: Command, timeout=None):
        assert isinstance(command, Command)
        argv = " ".join(command.argv)
        self.scripts.append(argv)
        if command.argv[0] != "bash":
            return type("R", (), {"exit_code": 0, "stdout": b"", "stderr": b""})
        exit_code, stdout = self.rewards.pop(0) if self.rewards else (0, b"")
        return type("R", (), {"exit_code": exit_code, "stdout": stdout, "stderr": b""})


class FakeFactory:
    class Backend:
        pass

    def __init__(self):
        self.backend = self.Backend()


class FakeHandle:
    def __init__(self, machine):
        self.machine = machine
        self.factory = FakeFactory()


def reward_output(value: str) -> tuple[int, str]:
    script_log = "verifier ran\n"
    return 0, (script_log + value).encode()


def fake_machines(rewards):
    """A patched daytona_task_machine handing out scripted fresh machines per arm."""
    machines = iter([FakeMachine([rewards[0]]), FakeMachine([rewards[1]])])

    class Handle:
        def __init__(self, machine):
            self.machine = machine
            self.factory = FakeFactory()

    class Ctx:
        async def __aenter__(self):
            return Handle(next(machines))

        async def __aexit__(self, *_args):
            return False

    return Ctx


def test_native_package_verifier_requires_the_package_test_script(repaired_task):
    assert native_package_verifier(repaired_task), "the codenet rows carry tests/test.sh"


def test_control_checks_run_both_arms_in_fresh_machines(repaired_task, monkeypatch):
    staged = []
    golden_machine = FakeMachine([reward_output("1")])
    noop_machine = FakeMachine([reward_output("0")])

    async def golden_upload(archive, target):
        staged.append(("golden", str(target)))

    async def noop_upload(archive, target):
        staged.append(("noop", str(target)))

    golden_machine.upload = golden_upload
    noop_machine.upload = noop_upload

    class Handle:
        def __init__(self, machine):
            self.machine = machine
            self.factory = FakeFactory()

    class Ctx:
        def __init__(self, machine):
            self.machine = machine

        async def __aenter__(self):
            return Handle(self.machine)

        async def __aexit__(self, *_args):
            return False

    handles = iter([Ctx(golden_machine), Ctx(noop_machine)])
    monkeypatch.setattr(backend, "daytona_task_machine", lambda _task: handles.__next__())
    monkeypatch.setattr(backend, "setup_user", lambda _backend: "root")

    checks = __import__("asyncio").run(native_package_control_checks(repaired_task, oracle_bearing=True))
    assert [(check.check, check.status.value) for check in checks] == [("golden", "pass"), ("noop", "pass")]
    # The verifier resources staged onto BOTH machines; the golden arm also staged the oracle.
    names = [name for name, _target in staged]
    assert names == ["golden", "golden", "noop"]
    assert all(_target.endswith(".tar") for _name, _target in staged)
    # The golden script ran the real solve.sh; both scripts ran the package test.sh and read the reward.
    for machine, with_oracle in ((golden_machine, True), (noop_machine, False)):
        script = " ".join(machine.scripts)
        assert "/tests/test.sh" in script and "cat /logs/verifier/reward.txt" in script
        assert ("/solution/solve.sh" in script) == with_oracle


def test_control_checks_fail_closed_on_a_verifier_that_cannot_fail(repaired_task, monkeypatch):
    class Ctx:
        async def __aenter__(self):
            return type(
                "H", (), {"machine": FakeMachine([reward_output("1"), reward_output("1")]), "factory": FakeFactory()}
            )()

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(backend, "daytona_task_machine", lambda _task: Ctx())
    monkeypatch.setattr(backend, "setup_user", lambda _backend: "root")
    checks = __import__("asyncio").run(native_package_control_checks(repaired_task, oracle_bearing=True))
    by_check = {check.check: check for check in checks}
    assert by_check["golden"].status.value == "pass"
    assert by_check["noop"].status.value == "fail", "a verifier that scores the noop 1 cannot grade"


def test_control_checks_fail_closed_on_a_missing_reward_file(repaired_task, monkeypatch):
    class Machine:
        def __init__(self, stdout):
            self.stdout = stdout

        async def upload(self, *_args):
            return None

        async def run(self, *_args):
            return type("R", (), {"exit_code": 0, "stdout": self.stdout, "stderr": b""})

    handles = iter([Machine(b""), Machine(b"not-a-number\n")])

    class Ctx:
        async def __aenter__(self):
            return type("H", (), {"machine": next(handles), "factory": FakeFactory()})()

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(backend, "daytona_task_machine", lambda _task: Ctx())
    monkeypatch.setattr(backend, "setup_user", lambda _backend: "root")
    checks = __import__("asyncio").run(native_package_control_checks(repaired_task, oracle_bearing=True))
    assert all(check.status.value == "fail" for check in checks), "a missing/unparseable reward fails closed"


def test_machine_death_reports_infra_error(repaired_task, monkeypatch):
    class Ctx:
        async def __aenter__(self):
            raise MachineTerminated("terminated by the provider")

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(backend, "daytona_task_machine", lambda _task: Ctx())
    monkeypatch.setattr(backend, "setup_user", lambda _backend: "root")
    checks = __import__("asyncio").run(native_package_control_checks(repaired_task, oracle_bearing=True))
    assert [check.status.value for check in checks] == ["infra_error", "infra_error"]
