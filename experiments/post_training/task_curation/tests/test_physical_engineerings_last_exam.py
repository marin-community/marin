# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The PLE dev release declares evaluation-only use and lowers the packages Harbor can run."""

import base64
import io
import tarfile
from collections.abc import Mapping

from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AnswerType, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.harbor_cohorts import OVERLAY_ARCHIVE, OVERLAY_SCRIPT
from experiments.post_training.task_curation.datasets.physical_engineerings_last_exam import tasks
from experiments.post_training.task_curation.sources import all_sources, require_accepted_task_format, runnable_sources

DIGEST = "sha256:" + "b" * 64
SOURCE = Source(
    dataset="google/physical-engineerings-last-exam", revision=tasks.REVISION, row="fixture", importer_revision="1"
)
TASK_TOML = (
    'schema_version = "1.3"\n\n'
    '[metadata]\ndomain = "Mechanical engineering"\ngrading = "checks"\n\n'
    '[verifier]\nenvironment_mode = "separate"\nnetwork_mode = "no-network"\ntimeout_sec = 4800.0\n\n'
    '[verifier.environment]\nnetwork_mode = "no-network"\ncpus = 4\nmemory_mb = 8192\n\n'
    '[agent]\nnetwork_mode = "no-network"\ntimeout_sec = 21600\n\n'
    '[environment]\nnetwork_mode = "public"\nos = "linux"\ncpus = 4\nmemory_mb = 8192\n'
    'storage_mb = 10240\nworkdir = "/filesystem"\n'
)
CONVERTIBLE = {
    "instruction.md": "Produce the flushing and passivation plan for the process cooling water loop.\n",
    "task.toml": TASK_TOML,
    "environment/Dockerfile": (
        "FROM python:3.12-slim\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends jq && rm -rf /var/lib/apt/lists/*\n"
        "COPY filesystem/ /filesystem/\n"
    ),
    "environment/filesystem/project/standards/note.txt": "Fixture standard.\n",
    "tests/Dockerfile": "FROM python:3.12-slim\nCOPY . /tests\nWORKDIR /filesystem\n",
    "tests/test.sh": "#!/usr/bin/env bash\necho 0.0 > /logs/verifier/reward.txt\n",
}
JUDGE_TASK_TOML = TASK_TOML + (
    '\n[verifier.env]\nJUDGE_BASE_URL = "${JUDGE_BASE_URL:-}"\nJUDGE_API_KEY = "${JUDGE_API_KEY:-}"\n'
)
TASK_IMAGE_TOML = TASK_TOML.replace(
    '[metadata]\ndomain = "Mechanical engineering"\ngrading = "checks"\n',
    '[metadata]\ndomain = "Mechanical engineering"\ngrading = "checks"\nverifier_image = "task"\n',
)


def _row(files: Mapping[str, str], *, name: str = "fixture-task") -> RawRow:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as package:
        for path, content in sorted(files.items()):
            member = tarfile.TarInfo(path)
            payload = content.encode()
            member.size = len(payload)
            member.mode = 0o755 if path.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(payload))
    return RawRow(name, SOURCE, {"name": name, "archive": buffer.getvalue()})


def _convert(files: Mapping[str, str], monkeypatch) -> TaskSpec | ImportRejection:
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    return tasks.convert_ple_package(_row(files), ConversionContext({}, None))


def test_the_declared_source_is_a_private_evaluation_population():
    """The card's gate reaches the catalog as an evaluation-only, private population."""
    source = tasks.source()

    assert source.intended_use is SourceUse.EVAL
    assert source.config is not None and source.config.intended_use is IntendedUse.EVAL
    assert source.info.data_restriction is DataRestriction.PRIVATE_ALWAYS
    assert source.declaration.type == "eval"
    require_accepted_task_format(source)


def test_the_catalog_registers_the_source_as_a_runnable_harbor_source():
    catalog = all_sources()

    assert catalog[tasks.source().info.id] is not None
    assert tasks.source().name in runnable_sources()


def test_the_receipt_carries_the_card_license_and_the_gate_terms_verbatim():
    source = tasks.source()
    receipt = source.info.license_receipt

    assert receipt is not None
    source.require_license()
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.PASS
    assert check.rule_id is LicenseCheckRule.PERMISSIVE
    assert receipt.license_ids == ("cc-by-4.0",)
    assert receipt.revision == source.config.source.revision

    terms = [evidence for evidence in receipt.evidence if evidence.kind == tasks.EVAL_ONLY_TERMS_KIND]
    assert len(terms) == 1
    # The gate names no license, so it must not turn the card's permissive license into a restriction.
    assert terms[0].license_ids == []
    assert terms[0].sha256 == tasks.README_SHA256
    assert receipt.classification is LicenseClass.PERMISSIVE


def test_a_package_with_its_own_verifier_image_lowers_onto_a_pinned_base_and_setup_overlay(monkeypatch):
    task = _convert(CONVERTIBLE, monkeypatch)

    assert isinstance(task, TaskSpec)
    environment = task.environment_requirements
    assert environment.docker_image == f"python:3.12-slim@{DIGEST}"
    assert environment.docker_build is None
    assert environment.working_directory == "/filesystem"
    assert f"sh /setup_files/{OVERLAY_SCRIPT}" in environment.setup_commands
    assert environment.network is NetworkPolicy.ALLOW
    assert environment.offline_after_setup is True
    assert [resource.path for resource in task.resources.worker][-2:] == [
        f"setup_files/{OVERLAY_ARCHIVE}",
        f"setup_files/{OVERLAY_SCRIPT}",
    ]
    assert task.answer_type is AnswerType.WORKSPACE_STATE


def test_the_packages_own_tests_grade_in_their_own_verifier_machine(monkeypatch):
    task = _convert(CONVERTIBLE, monkeypatch)

    assert isinstance(task, TaskSpec)
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    verifier = task.grader.placement.environment
    build = verifier.docker_build
    assert build is not None and verifier.docker_image is None
    dockerfile = next(resource for resource in build.files if resource.path == "Dockerfile")
    assert base64.b64decode(dockerfile.source.content_base64).decode().startswith(f"FROM python:3.12-slim@{DIGEST}")
    assert verifier.working_directory == "/filesystem"
    assert {resource.path for resource in task.resources.verifier} == {"Dockerfile", "test.sh"}
    assert [reward.path for reward in task.grader.reward.files] == [
        "/logs/verifier/reward.json",
        "/logs/verifier/reward.txt",
    ]


def test_a_mapped_package_pins_its_persisted_verifier_image(monkeypatch):
    pinned = "cr.hf.co/open-athena/ple-verifiers@sha256:" + "a" * 64
    monkeypatch.setattr(tasks, "VERIFIER_IMAGES", {"fixture-task": pinned})

    task = _convert(CONVERTIBLE, monkeypatch)

    assert isinstance(task, TaskSpec)
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    verifier = task.grader.placement.environment
    assert verifier.docker_image == pinned
    assert verifier.docker_build is None
    assert verifier.working_directory == "/filesystem"


def test_the_real_verifier_image_mapping_is_used_for_a_converted_package(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    assert "cooling-water-flush-plan" in tasks.VERIFIER_IMAGES
    task = tasks.convert_ple_package(_row(CONVERTIBLE, name="cooling-water-flush-plan"), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert task.grader.placement.environment.docker_image == tasks.VERIFIER_IMAGES["cooling-water-flush-plan"]
    assert task.grader.placement.environment.docker_build is None


def test_a_package_graded_in_an_image_built_from_the_task_image_defers(monkeypatch):
    package = {name: content for name, content in CONVERTIBLE.items() if name != "tests/Dockerfile"}
    package["task.toml"] = TASK_IMAGE_TOML

    rejection = _convert(package, monkeypatch)

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert "built from the task's own image plus tests/" in rejection.detail


def test_a_package_whose_verifier_reads_a_judge_endpoint_defers(monkeypatch):
    rejection = _convert({**CONVERTIBLE, "task.toml": JUDGE_TASK_TOML}, monkeypatch)

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "verifier_host_credential"
    assert "JUDGE_API_KEY" in rejection.detail


def test_a_package_that_serves_mcp_from_its_own_container_defers(monkeypatch):
    servers = (
        '\n[[environment.mcp_servers]]\nname = "apps"\ntransport = "streamable-http"\n'
        'url = "http://127.0.0.1:8000/mcp/"\n'
    )

    rejection = _convert({**CONVERTIBLE, "task.toml": CONVERTIBLE["task.toml"] + servers}, monkeypatch)

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert "MCP servers" in rejection.detail
