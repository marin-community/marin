# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile

from shellbox.machine import NetworkPolicy
from taskcompendium.models import GraderMachine, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import programgym

BASE = "ubuntu:24.04@sha256:" + "b" * 64
TASK_TOML = """\
schema_version = "1.3"

[verifier]
timeout_sec = 900.0
environment_mode = "separate"

[verifier.environment]
cpus = 8
memory_mb = 16384
storage_mb = 30720
workdir = "/workspace"

[agent]
timeout_sec = 7200.0
network_mode = "allowlist"
allowed_hosts = ["api.anthropic.com", "api.openai.com"]

[environment]
cpus = 8
memory_mb = 16384
storage_mb = 30720
network_mode = "public"
"""
PACKAGE = {
    "instruction.md": "Rebuild the binary's behavior from its documentation.\n",
    "task.toml": TASK_TOML,
    "environment/Dockerfile": f"FROM {BASE}\nWORKDIR /workspace\nRUN cargo --version\n",
    "environment/docker-compose.yaml": (
        """\
services:
  main:
    build:
      args:
        PROGRAMGYM_NPM_REGISTRY: ${PROGRAMGYM_NPM_REGISTRY:-https://registry.npmjs.org/}
"""
    ),
    "tests/Dockerfile": f"FROM {BASE}\nCOPY test.sh /tests/test.sh\n",
    "tests/test.sh": "#!/usr/bin/env bash\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\n",
    "tests/programgym_task.json": '{"branches": {}}\n',
}
ROW_SOURCE = Source(dataset="ProgramGym/programgym-1648", revision="rev", row="0", importer_revision="1")


def _archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in sorted(files.items()):
            payload = content.encode()
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(member, io.BytesIO(payload))
    return buffer.getvalue()


def _row(files: dict[str, str] | None = None) -> RawRow:
    return RawRow(id="task_a", source=ROW_SOURCE, data={"name": "task_a", "archive": _archive(files or PACKAGE)})


def test_convert_lowers_the_pinned_package_offline():
    task = programgym.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    agent = task.environment_requirements
    assert agent.network == NetworkPolicy.DENY
    assert agent.docker_build is not None and agent.docker_image is None
    assert (agent.cpus, agent.memory_mb, agent.storage_mb) == (8, 16384, 30720)
    assert agent.working_directory == "/workspace"
    grader = task.grader
    assert grader.argv == ("bash", "/tests/test.sh")
    placement = grader.placement
    assert isinstance(placement, GraderMachine)
    assert placement.environment.network == NetworkPolicy.DENY


def test_convert_defers_an_allowlist_that_names_a_host_the_task_needs():
    toml = TASK_TOML.replace(
        'allowed_hosts = ["api.anthropic.com", "api.openai.com"]', 'allowed_hosts = ["api.openai.com", "pypi.org"]'
    )

    result = programgym.convert(_row({**PACKAGE, "task.toml": toml}), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.UNSUPPORTED
    assert result.reason == programgym.ALLOWLIST_REASON
    assert "pypi.org" in result.detail
