# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import tarfile

from shellbox.machine import NetworkPolicy
from taskcompendium.models import GraderMachine, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import programgym
from experiments.post_training.task_curation.environment_fidelity import CONTEXT_DIR
from experiments.post_training.task_curation.resource_blobs import ContentAddressedBlobs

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
    "environment/Dockerfile": (
        f"FROM {BASE}\nWORKDIR /workspace\nCOPY executable /workspace/executable\nRUN cargo --version\n"
    ),
    "environment/executable": "binary\n",
    "environment/docker-compose.yaml": (
        """\
services:
  main:
    build:
      args:
        PROGRAMGYM_NPM_REGISTRY: ${PROGRAMGYM_NPM_REGISTRY:-https://registry.npmjs.org/}
"""
    ),
    "tests/Dockerfile": (
        f"FROM {BASE}\nWORKDIR /workspace\nCOPY test.sh /tests/test.sh\nCOPY executable /workspace/executable\n"
    ),
    "tests/executable": "binary\n",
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


def test_convert_lowers_the_pinned_package_offline_onto_its_base_image():
    task = programgym.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    agent = task.environment_requirements
    assert agent.network == NetworkPolicy.DENY
    # The package's Dockerfile becomes its pinned base image plus a start-time overlay.
    assert agent.docker_image == BASE
    assert agent.docker_build is None
    assert agent.setup_commands[0] == programgym.F_OVERLAY_SETUP
    assert (agent.cpus, agent.memory_mb, agent.storage_mb) == (8, 16384, 30720)
    assert agent.working_directory == "/workspace"
    assert {resource.path for resource in task.resources.worker} >= {
        f"setup_files/{programgym.OVERLAY_ARCHIVE}",
        f"setup_files/{programgym.OVERLAY_SCRIPT}",
    }

    grader = task.grader
    assert grader.argv == ("bash", "/tests/test.sh")
    placement = grader.placement
    assert isinstance(placement, GraderMachine)
    assert placement.environment.network == NetworkPolicy.DENY
    assert placement.environment.docker_image == BASE
    assert placement.environment.docker_build is None
    assert placement.environment.setup_commands[0] == programgym.V_FOVERLAY_SETUP
    assert placement.environment.setup_commands[-1] == programgym.V_WORKSPACE_WRITABLE
    assert (placement.environment.cpus, placement.environment.memory_mb) == (8, 16384)
    assert {resource.path for resource in task.resources.verifier} >= {
        programgym.VERIFIER_OVERLAY_ARCHIVE,
        programgym.VERIFIER_OVERLAY_SCRIPT,
    }


def test_convert_defers_an_allowlist_that_names_a_host_the_task_needs():
    toml = TASK_TOML.replace(
        'allowed_hosts = ["api.anthropic.com", "api.openai.com"]', 'allowed_hosts = ["api.openai.com", "pypi.org"]'
    )

    result = programgym.convert(_row({**PACKAGE, "task.toml": toml}), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.UNSUPPORTED
    assert result.reason == programgym.ALLOWLIST_REASON
    assert "pypi.org" in result.detail


def test_convert_publishes_each_build_context_file_as_a_shared_blob(tmp_path):
    blobs = ContentAddressedBlobs(str(tmp_path))

    task = programgym.convert(_row(), ConversionContext({}, None, blobs=blobs))

    assert isinstance(task, TaskSpec)
    worker = [r for r in task.resources.worker if r.path.startswith(f"setup_files/{CONTEXT_DIR}/")]
    verifier = [r for r in task.resources.verifier if r.path.startswith(f"{CONTEXT_DIR}/")]
    assert [resource.path.rsplit("/", 1)[-1] for resource in worker] == ["executable"]
    assert sorted(resource.path.rsplit("/", 1)[-1] for resource in verifier) == ["executable", "test.sh"]
    assert all(resource.source.kind == "object_file" for resource in worker + verifier)

    # A fixture the agent and verifier contexts share is one stored blob, not one copy per task side.
    agent_executable = next(resource for resource in worker if resource.path.endswith("/executable"))
    verifier_executable = next(resource for resource in verifier if resource.path.endswith("/executable"))
    assert agent_executable.source == verifier_executable.source
    assert len(list(tmp_path.iterdir())) == 2

    # The setup scripts stay inline; only the build context is published.
    scripts = [
        resource
        for resource in (*task.resources.worker, *task.resources.verifier)
        if resource.path.endswith((programgym.OVERLAY_SCRIPT, programgym.VERIFIER_OVERLAY_SCRIPT))
    ]
    assert len(scripts) == 2
    assert all(resource.source.kind == "inline_file" for resource in scripts)


def test_convert_relaxes_the_exact_debian_revisions_the_package_pins():
    dockerfile = (
        f"FROM {BASE}\nWORKDIR /workspace\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends "
        'ca-certificates=20250419~deb12u1 git=1:2.39.5-0+deb12u3 -o Dpkg::Options::="--force-confold"\n'
    )
    files = {
        **PACKAGE,
        "environment/Dockerfile": dockerfile,
        "tests/Dockerfile": dockerfile.replace("FROM", "FROM", 1),
    }

    task = programgym.convert(_row(files), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    verifier_script = next(
        resource for resource in task.resources.verifier if resource.path.endswith(programgym.VERIFIER_OVERLAY_SCRIPT)
    )
    script = base64.b64decode(verifier_script.source.content_base64).decode()
    assert "ca-certificates=20250419~deb12u1" not in script
    assert "ca-certificates " in script
    assert 'Dpkg::Options::="--force-confold"' in script


def test_convert_defers_a_package_whose_own_download_url_is_gone(monkeypatch):
    script = "#!/bin/sh\ncurl -fsSL https://example.invalid/gone.tar.gz -o /tmp/gone.tar.gz\n"
    files = {**PACKAGE, "environment/download.sh": script, "tests/download.sh": script}
    monkeypatch.setattr(programgym, "url_is_gone", lambda url: url == "https://example.invalid/gone.tar.gz")

    result = programgym.convert(_row(files), ConversionContext({}, None))

    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.UNSUPPORTED
    assert result.reason == programgym.DEPENDENCY_UNAVAILABLE
    assert "gone.tar.gz" in result.detail


def test_convert_keeps_a_package_whose_download_url_answers(monkeypatch):
    script = "#!/bin/sh\ncurl -fsSL https://example.test/live.tar.gz -o /tmp/live.tar.gz\n"
    files = {**PACKAGE, "environment/download.sh": script, "tests/download.sh": script}
    monkeypatch.setattr(programgym, "url_is_gone", lambda url: False)

    assert isinstance(programgym.convert(_row(files), ConversionContext({}, None)), TaskSpec)
