# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The FineEnvs Harbor repositories lower through the shared Harbor package path."""

import io
import tarfile
from collections.abc import Mapping

from finestore.rl.licenses import LicenseCheckVerdict, check_license
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AgentMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import fineenvs_harbor
from experiments.post_training.task_curation.datasets.fineenvs_harbor import convert_fineproof
from experiments.post_training.task_curation.pipeline import HarborRepoSource
from experiments.post_training.task_curation.source import TaskFormat

DIGEST = "sha256:" + "a" * 64
IMAGE = f"example.test/fixture@{DIGEST}"
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")


def _archive(files: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as package:
        for name, content in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(content.encode())
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(content.encode()))
    return buffer.getvalue()


def _row(files: Mapping[str, str], *, name: str = "fixture-task") -> RawRow:
    return RawRow(name, SOURCE, {"name": name, "archive": _archive(files)})


MIMO_PACKAGE = {
    "instruction.md": "Fix the failing transaction test.\n",
    "task.toml": (
        f"""schema_version = "1.4"

[verifier]
timeout_sec = 600.0
user = "root"

[agent]
timeout_sec = 60.0

[environment]
docker_image = "{IMAGE}"
workdir = "/testbed"
cpus = 2
memory_mb = 4096
network_mode = "public"

[environment.healthcheck]
command = "bash -c 'touch /var/lib/mimo/ready'"
timeout_sec = 30.0
retries = 0
"""
    ),
    "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n",
}
PLAIN_PACKAGE_TOML = f"""schema_version = "1.4"

[verifier]
timeout_sec = 600.0
user = "root"

[agent]
timeout_sec = 60.0

[environment]
docker_image = "{IMAGE}"
workdir = "/testbed"
cpus = 2
memory_mb = 4096
network_mode = "public"
"""
FINEPROOF_PACKAGE = {
    "instruction.md": "Write a proof of the statement.\n",
    "task.toml": (
        """schema_version = "1.4"

[agent]
timeout_sec = 60.0
network_mode = "no-network"

[environment]
cpus = 1
memory_mb = 2048
workdir = "/workspace"

[verifier]
timeout_sec = 600.0
environment_mode = "separate"
env = { JUDGE_API_KEY = "${JUDGE_API_KEY}", JUDGE_MODEL = "${JUDGE_MODEL:-openai/gpt-oss-20b}" }
"""
    ),
    "environment/Dockerfile": "FROM python:3.12-slim\nRUN mkdir -p /workspace\nWORKDIR /workspace\n",
    "tests/test.sh": "exec python3 /tests/grade.py\n",
}


def test_a_mimo_package_keeps_its_pinned_image_setup_healthcheck_and_tests():
    (code, _, _, _) = fineenvs_harbor.sources()
    task = code.config.convert(_row(MIMO_PACKAGE), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    environment = task.environment_requirements
    assert environment.docker_image == IMAGE
    assert environment.docker_build is None
    assert environment.working_directory == "/testbed"
    assert environment.network is NetworkPolicy.ALLOW
    assert environment.readiness is None
    assert any("touch /var/lib/mimo/ready" in command for command in environment.setup_commands)
    assert environment.setup_commands[0].startswith("mkdir -p /logs/agent")
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert "/logs/verifier/reward.txt" in [reward.path for reward in task.grader.reward.files]


def test_a_fineproof_package_whose_verifier_reads_host_values_is_deferred():
    result = convert_fineproof(_row(FINEPROOF_PACKAGE), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.reason == "verifier_host_credential"
    assert "JUDGE_API_KEY" in result.detail
    assert "JUDGE_MODEL" in result.detail


def test_a_package_without_host_verifier_values_still_lowers():
    package = dict(MIMO_PACKAGE)
    package["task.toml"] = PLAIN_PACKAGE_TOML

    task = convert_fineproof(_row(package), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.environment_requirements.docker_image == IMAGE


def test_general_package_mcp_servers_are_rejected_by_the_importer():
    (_, general, _, _) = fineenvs_harbor.sources()
    package = dict(MIMO_PACKAGE)
    package["task.toml"] = MIMO_PACKAGE["task.toml"] + (
        '\n[[environment.mcp_servers]]\nname = "ledger"\ntransport = "streamable-http"\nurl = "http://127.0.0.1:39101/mcp"\n'
    )

    result = general.config.convert(_row(package), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.detail == "MCP servers outside a Compose service group"


def test_the_four_declarations_pin_their_repositories_and_apache_license():
    sources = fineenvs_harbor.sources()

    assert [source.info.id for source in sources] == [
        "FineEnvs:MiMo-V2.6-RL-harbor-code",
        "FineEnvs:MiMo-V2.6-RL-harbor-general",
        "FineEnvs:MiMo-V2.6-RL-harbor-music",
        "FineEnvs:fineproof-envs-train",
    ]
    assert {source.info.task_format for source in sources} == {TaskFormat.HARBOR}
    for source in sources:
        pin = source.config.source
        assert isinstance(pin, HarborRepoSource)
        assert pin.root == "tasks"
        receipt = source.info.license_receipt
        assert receipt is not None
        assert "apache-2.0" in receipt.license_ids
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
