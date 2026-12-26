# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The FineEnvs Harbor declarations lower package directories with their own setup and verifier."""

import base64
import io
import tarfile
from collections.abc import Mapping

import pytest
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.fineenvs_harbor import (
    convert_mimo_package,
    convert_repo2rlenv_package,
    sources,
)
from experiments.post_training.task_curation.source import TaskFormat

DIGEST = "sha256:" + "a" * 64
IMAGE = f"docker.io/xiaomimimo/mimo-v2.6-rl-oss@{DIGEST}"
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")
DECLARED_IDS = frozenset(
    {
        "FineEnvs:MiMo-V2.6-RL-harbor-terminal",
        "FineEnvs:MiMo-V2.6-RL-harbor-webdev",
        "FineEnvs:repo2rlenv-cli-gym",
        "FineEnvs:repo2rlenv-code-instruct",
        "FineEnvs:repo2rlenv-commit-runtime",
    }
)


def package_row(files: Mapping[str, str], *, name: str = "fixture_task") -> RawRow:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as package:
        for path, content in sorted(files.items()):
            member = tarfile.TarInfo(path)
            member.size = len(content.encode())
            member.mode = 0o755 if path.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(content.encode()))
    return RawRow(name, SOURCE, {"name": name, "archive": buffer.getvalue()})


def mimo_package(*, healthcheck: str | None = None) -> dict[str, str]:
    setup = (
        "" if healthcheck is None else f'\n[environment.healthcheck]\ncommand = "{healthcheck}"\ntimeout_sec = 900.0\n'
    )
    return {
        "instruction.md": "Repair the workflow engine.\n",
        "task.toml": (
            'version = "1.4"\n\n[verifier]\ntimeout_sec = 120.0\n\n[agent]\ntimeout_sec = 60.0\n\n'
            f'[environment]\nworkdir = "/app"\ndocker_image = "{IMAGE}"\n{setup}'
        ),
        "environment/Dockerfile": f"FROM {IMAGE}\n",
        "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
        "tests/test_outputs.py": "def test_fixture():\n    assert True\n",
    }


def test_the_five_declared_sources_are_agentic_harbor_repositories():
    declared = sources()

    assert {source.info.id for source in declared} == DECLARED_IDS
    for source in declared:
        assert source.info.task_format is TaskFormat.HARBOR
        assert "agentic" in source.info.tags
        assert source.declaration.status == "Available"
        assert source.config.source.root == "tasks"
        assert source.config.source.revision == source.info.license_receipt.revision


@pytest.mark.parametrize("source", sources(), ids=lambda source: source.info.id)
def test_each_source_names_one_pinned_hugging_face_repository(source):
    assert source.config.source.repo in source.info.upstream_url
    assert source.config.source.revision in source.info.upstream_url
    assert source.config.dataset.revision == source.config.source.revision


def test_the_mimo_healthcheck_becomes_the_environment_setup_step():
    task = convert_mimo_package(
        package_row(mimo_package(healthcheck="bash /opt/mimo/setup.sh")), ConversionContext({}, None)
    )

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == "Repair the workflow engine.\n"
    assert "bash /opt/mimo/setup.sh" in task.environment_requirements.setup_commands
    assert task.environment_requirements.readiness is None
    assert task.environment_requirements.docker_image == IMAGE


def test_a_mimo_package_without_a_healthcheck_keeps_no_setup_step():
    task = convert_mimo_package(package_row(mimo_package()), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.environment_requirements.readiness is None
    assert not any("mimo" in command for command in task.environment_requirements.setup_commands)


def test_the_mimo_verifier_is_the_packages_own_test_script():
    task = convert_mimo_package(
        package_row(mimo_package(healthcheck="bash /opt/mimo/setup.sh")), ConversionContext({}, None)
    )

    assert isinstance(task, TaskSpec)
    assert [resource.path for resource in task.resources.verifier] == ["test.sh", "test_outputs.py"]
    assert [reward.path for reward in task.grader.reward.files] == [
        "/logs/verifier/reward.json",
        "/logs/verifier/reward.txt",
    ]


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
    task = convert_repo2rlenv_package(package_row(repo2rlenv_package(compose=EGRESS_GUARD)), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert "printf '%s\\n' '0.0.0.0 pypi.org' '0.0.0.0 github.com' >> /etc/hosts" in (
        task.environment_requirements.setup_commands
    )
    assert task.environment_requirements.readiness is None
    assert task.environment_requirements.docker_image == IMAGE


def test_a_repo2rlenv_package_without_a_guard_keeps_no_host_pins():
    task = convert_repo2rlenv_package(package_row(repo2rlenv_package()), ConversionContext({}, None))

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
    rejection = convert_repo2rlenv_package(package_row(repo2rlenv_package(compose=compose)), ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert rejection.detail == detail


def test_a_go_build_step_uses_the_toolchain_the_image_ships():
    dockerfile = (
        f"FROM {IMAGE}\n"
        "RUN export PATH=/usr/local/go125/bin:$PATH && cd /workspace && go mod download && go build ./...\n"
    )
    files = repo2rlenv_package()
    files["environment/Dockerfile"] = dockerfile
    files["task.toml"] = 'version = "1.0"\n\n[verifier]\ntimeout_sec = 300.0\n'

    task = convert_repo2rlenv_package(package_row(files), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    build = task.environment_requirements.docker_build
    assert build is not None
    source = next(file for file in build.files if file.path == "Dockerfile").source
    text = base64.b64decode(source.content_base64).decode()
    assert "/usr/local/go125" not in text
    assert "export GOTOOLCHAIN=auto && export PATH=$PATH:/usr/local/go/bin" in text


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


@pytest.mark.parametrize(
    "source_id",
    [
        "FineEnvs:MiMo-V2.6-RL-harbor-terminal",
        "FineEnvs:MiMo-V2.6-RL-harbor-webdev",
        "FineEnvs:repo2rlenv-code-instruct",
        "FineEnvs:repo2rlenv-commit-runtime",
    ],
)
def test_the_apache_releases_pass_the_pinned_license_policy(source_id):
    source = next(source for source in sources() if source.info.id == source_id)
    receipt = source.info.license_receipt

    source.require_license()
    assert receipt is not None
    assert receipt.license_ids == ("apache-2.0",)
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
