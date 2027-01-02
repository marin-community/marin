# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The FineEnvs Harbor repositories lower through the shared Harbor package path."""

import base64
import io
import tarfile
from collections.abc import Mapping

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AgentMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.fineenvs_harbor import (
    MUSIC_ABCMIDI_SETUP,
    convert_fineproof,
    convert_mimo,
    convert_repo2rlenv_package,
    sources,
)
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.sources import all_sources

DIGEST = "sha256:" + "a" * 64
IMAGE = f"docker.io/xiaomimimo/mimo-v2.6-rl-oss@{DIGEST}"
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")
DECLARED_IDS = frozenset(
    {
        "FineEnvs:MiMo-V2.6-RL-harbor-code",
        "FineEnvs:MiMo-V2.6-RL-harbor-general",
        "FineEnvs:MiMo-V2.6-RL-harbor-music",
        "FineEnvs:MiMo-V2.6-RL-harbor-terminal",
        "FineEnvs:MiMo-V2.6-RL-harbor-webdev",
        "FineEnvs:fineproof-envs-train",
        "FineEnvs:repo2rlenv-cli-gym",
        "FineEnvs:repo2rlenv-code-instruct",
        "FineEnvs:repo2rlenv-commit-runtime",
    }
)
EXCEPTED_IDS = {"FineEnvs:repo2rlenv-cli-gym"}
PERMISSIVE_IDS = DECLARED_IDS - EXCEPTED_IDS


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


def _source(recipe_name: str):
    return next(source for source in sources() if source.config.name == recipe_name)


def mimo_package(*, healthcheck: str | None = None) -> dict[str, str]:
    setup = (
        "" if healthcheck is None else f'\n[environment.healthcheck]\ncommand = "{healthcheck}"\ntimeout_sec = 900.0\n'
    )
    return {
        "instruction.md": "Fix the failing transaction test.\n",
        "task.toml": (
            f'schema_version = "1.4"\n\n[verifier]\ntimeout_sec = 600.0\nuser = "root"\n\n'
            f'[agent]\ntimeout_sec = 60.0\nnetwork_mode = "public"\n\n'
            f'[environment]\ndocker_image = "{IMAGE}"\nworkdir = "/testbed"\ncpus = 2\nmemory_mb = 4096\n'
            f'network_mode = "public"\n{setup}'
        ),
        "environment/Dockerfile": f"FROM {IMAGE}\n",
        "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
        "tests/test_outputs.py": "def test_fixture():\n    assert True\n",
    }


PLAIN_PACKAGE_TOML = (
    f'schema_version = "1.4"\n\n[verifier]\ntimeout_sec = 600.0\nuser = "root"\n\n'
    f'[agent]\ntimeout_sec = 60.0\n\n[environment]\ndocker_image = "{IMAGE}"\nworkdir = "/testbed"\n'
    'cpus = 2\nmemory_mb = 4096\nnetwork_mode = "public"\n'
)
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


def test_the_declared_sources_are_agentic_harbor_repositories():
    declared = sources()

    assert {source.info.id for source in declared} == DECLARED_IDS
    for source in declared:
        assert source.info.task_format is TaskFormat.HARBOR
        assert "agentic" in source.info.tags
        assert source.declaration.status == "Available"
        assert source.config.source.root == "tasks"
        assert source.config.source.repo == f"FineEnvs/{source.info.upstream_dataset}"
        assert source.config.source.revision == source.info.license_receipt.revision
        assert source.config.source.revision in source.info.upstream_url


def test_a_mimo_package_keeps_its_pinned_image_setup_healthcheck_and_tests():
    convert = _source("fineenvs-mimo-code").config.convert
    task = convert(_row(mimo_package(healthcheck="bash /opt/mimo/setup.sh")), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    environment = task.environment_requirements
    assert environment.docker_image == IMAGE
    assert environment.docker_build is None
    assert environment.working_directory == "/testbed"
    assert environment.network is NetworkPolicy.ALLOW
    assert environment.readiness is None
    assert any("bash /opt/mimo/setup.sh" in command for command in environment.setup_commands)
    assert environment.setup_commands[0].startswith("mkdir -p /logs/agent")
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert "/logs/verifier/reward.txt" in [reward.path for reward in task.grader.reward.files]
    assert [resource.path for resource in task.resources.verifier] == ["test.sh", "test_outputs.py"]


def test_a_mimo_package_without_a_healthcheck_keeps_no_setup_step():
    task = convert_mimo(_row(mimo_package()), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.environment_requirements.readiness is None
    assert not any("mimo" in command for command in task.environment_requirements.setup_commands)


def test_the_music_source_appends_its_setup_to_the_package_setup():
    convert = _source("fineenvs-mimo-music").config.convert
    package = mimo_package(healthcheck="bash /opt/mimo/setup.sh")
    task = convert(_row(package), ConversionContext({}, None))
    code_task = convert_mimo(_row(package), ConversionContext({}, None))

    assert isinstance(task, TaskSpec) and isinstance(code_task, TaskSpec)
    assert task.environment_requirements.setup_commands == (
        *code_task.environment_requirements.setup_commands,
        MUSIC_ABCMIDI_SETUP,
    )
    assert task.environment_requirements.network is NetworkPolicy.ALLOW


def repo2rlenv_package(*, compose: str | None = None) -> dict[str, str]:
    files = {
        "instruction.md": "Implement the route extractor.\n",
        "task.toml": (
            'version = "1.0"\n\n[verifier]\ntimeout_sec = 300.0\n\n' f'[environment]\ndocker_image = "{IMAGE}"\n'
        ),
        "tests/test.sh": "#!/bin/bash\necho 0.0 > /logs/verifier/reward.txt\n",
        "solution/patch.diff": "diff --git a/module.py b/module.py\n",
    }
    if compose is not None:
        files["environment/docker-compose.yaml"] = compose
    return files


EGRESS_GUARD = """services:
  main:
    extra_hosts:
      - "pypi.org:0.0.0.0"
      - "github.com:0.0.0.0"
"""


def test_the_egress_guard_hosts_become_an_environment_setup_step():
    task = convert_repo2rlenv_package(_row(repo2rlenv_package(compose=EGRESS_GUARD)), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert "printf '%s\\n' '0.0.0.0 pypi.org' '0.0.0.0 github.com' >> /etc/hosts" in (
        task.environment_requirements.setup_commands
    )
    assert task.environment_requirements.readiness is None
    assert task.environment_requirements.docker_image == IMAGE


def test_a_repo2rlenv_package_without_a_guard_keeps_no_host_pins():
    task = convert_repo2rlenv_package(_row(repo2rlenv_package()), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert all("/etc/hosts" not in command for command in task.environment_requirements.setup_commands)


@pytest.mark.parametrize(
    "compose, detail",
    [
        ("services:\n  main: {}\n  redis:\n    image: redis\n", "compose_sidecar_services"),
        ("services:\n  main:\n    network_mode: none\n", "compose_service_settings"),
    ],
    ids=["sidecar", "service-setting"],
)
def test_a_compose_file_that_declares_more_than_host_pins_defers_the_task(compose, detail):
    rejection = convert_repo2rlenv_package(_row(repo2rlenv_package(compose=compose)), ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert rejection.detail == detail


def test_a_go_build_step_fetches_the_toolchain_go_mod_requires():
    dockerfile = (
        f"FROM {IMAGE}\n"
        "RUN export PATH=/usr/local/go125/bin:$PATH && cd /workspace && go mod download && go build ./...\n"
    )
    files = repo2rlenv_package()
    files["environment/Dockerfile"] = dockerfile
    files["task.toml"] = 'version = "1.0"\n\n[verifier]\ntimeout_sec = 300.0\n'

    task = convert_repo2rlenv_package(_row(files), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    build = task.environment_requirements.docker_build
    assert build is not None
    source = next(file for file in build.files if file.path == "Dockerfile").source
    text = base64.b64decode(source.content_base64).decode()
    assert "/usr/local/go125" not in text
    assert "export GOTOOLCHAIN=auto && export PATH=$PATH:/usr/local/go/bin" in text


def test_a_fineproof_package_whose_verifier_reads_host_values_is_deferred():
    result = convert_fineproof(_row(FINEPROOF_PACKAGE), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.reason == "verifier_host_credential"
    assert "JUDGE_API_KEY" in result.detail
    assert "JUDGE_MODEL" in result.detail


def test_a_package_without_host_verifier_values_still_lowers():
    package = dict(FINEPROOF_PACKAGE)
    package["task.toml"] = PLAIN_PACKAGE_TOML

    task = convert_fineproof(_row(package), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.environment_requirements.docker_image == IMAGE


def test_general_package_mcp_servers_are_rejected_by_the_importer():
    package = dict(mimo_package())
    package["task.toml"] = mimo_package()["task.toml"] + (
        '\n[[environment.mcp_servers]]\nname = "ledger"\ntransport = "streamable-http"\nurl = "http://127.0.0.1:39101/mcp"\n'
    )

    result = _source("fineenvs-mimo-general").config.convert(_row(package), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.detail == "MCP servers outside a Compose service group"


def test_the_permissive_sources_pass_the_pinned_license_policy():
    """Every declared source's dataset evidence passes, and admission follows the model records.

    ``fineproof-envs-train`` grades with a host judge and its receipt marks model-generated
    outputs without naming the model, so it escalates on the model check even though its dataset
    evidence is permissive: naming a model is what would let it be admitted.
    """
    for source_id in PERMISSIVE_IDS:
        source = next(source for source in sources() if source.info.id == source_id)
        receipt = source.info.license_receipt

        assert receipt is not None
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
        if receipt.model_generated_outputs and not receipt.models:
            with pytest.raises(ValueError, match="blocks ingest"):
                source.require_license()
            continue
        source.require_license()


def test_the_cli_gym_mixed_source_card_requires_review():
    source = next(source for source in sources() if source.info.id == "FineEnvs:repo2rlenv-cli-gym")
    receipt = source.info.license_receipt

    assert receipt is not None
    assert receipt.license_ids == ("other",)
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.ESCALATE
    assert check.rule_id is LicenseCheckRule.THIRD_PARTY
    with pytest.raises(ValueError, match="blocks ingest"):
        source.require_license()


def test_the_catalog_registers_the_permissive_sources_as_train_data():
    catalog = all_sources()

    for source in sources():
        if source.info.id not in PERMISSIVE_IDS:
            continue
        registered = catalog.get(source.info.id)
        assert registered is not None
        assert registered.intended_use is SourceUse.TRAIN
        check = check_license(registered.info.license_receipt)
        assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
