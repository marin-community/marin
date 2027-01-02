# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs Repo2RLEnv declarations lower their task directories through the Harbor importer."""

import io
import tarfile
from collections.abc import Mapping

import pytest
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.models import GraderMachine, ScriptGrader
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse

from experiments.post_training.task_curation.datasets import fineenvs_repo2rlenv, harbor_cohorts
from experiments.post_training.task_curation.datasets.fineenvs_repo2rlenv import RELEASES
from experiments.post_training.task_curation.datasets.harbor_cohorts import OVERLAY_SCRIPT
from experiments.post_training.task_curation.environment_fidelity import SETUP_ROOT, FixtureFile
from experiments.post_training.task_curation.harbor_packages import package_archive
from experiments.post_training.task_curation.source import SourceOrigin, TaskFormat
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar

DIGEST = "sha256:" + "a" * 64
PACKAGE = {
    "instruction.md": "Repair the fixture repository.\n",
    "task.toml": (
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
        '[environment]\nworkdir = "/workspace"\n'
    ),
    "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /workspace\nRUN echo built > build.txt\n",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}
APACHE_IDS = frozenset(
    {
        "FineEnvs:repo2rlenv-cve-patches",
        "FineEnvs:repo2rlenv-equivalence-tests",
        "FineEnvs:repo2rlenv-pr-diff",
        "FineEnvs:repo2rlenv-pr-runtime",
    }
)
MIXED_IDS = frozenset({"FineEnvs:repo2rlenv-dataarc", "FineEnvs:repo2rlenv-endless-terminals"})
REPAIRED_MIXED_IDS = frozenset(
    {
        "FineEnvs:repo2rlenv-programgen",
        "FineEnvs:repo2rlenv-r2e",
        "FineEnvs:repo2rlenv-r2e-gym",
        "FineEnvs:repo2rlenv-scaler",
    }
)
P1_IDS = frozenset({"FineEnvs:repo2rlenv-pr-runtime"}) | REPAIRED_MIXED_IDS


def package_row(files: Mapping[str, str] = PACKAGE) -> dict:
    """One reader-shaped raw row, as ``package_rows`` yields it."""
    return {
        "name": "task_000010",
        "archive": pack_tar(
            {name: (content.encode(), 0o755 if name.endswith(".sh") else 0o644) for name, content in files.items()}
        ),
    }


def _source(recipe_name: str):
    return next(source for source in fineenvs_repo2rlenv.sources() if source.config.name == recipe_name)


@pytest.mark.parametrize("release", RELEASES, ids=lambda release: release.dataset)
def test_a_release_task_directory_lowers_onto_a_shared_base_with_a_setup_overlay(monkeypatch, release):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = fineenvs_repo2rlenv._release(release)

    assert source.info.id == source_identifier(SourceOrigin.FINEENVS, release.source_dataset, None, None)
    assert source.info.task_format is TaskFormat.HARBOR
    assert source.config.intended_use is IntendedUse.TRAIN
    source_reader = source.config.source
    assert (source_reader.name, source_reader.revision, source_reader.root) == (
        release.dataset,
        release.revision,
        "tasks",
    )

    task = converted_task(source.config, package_row())
    assert task.context.events[0].content == PACKAGE["instruction.md"]
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"python:3.12-slim@{DIGEST}"
    assert requirements.setup_commands[0] == f"sh {SETUP_ROOT}/{OVERLAY_SCRIPT}"
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]


def test_the_overlay_fixture_archive_uses_a_zip_safe_timestamp():
    archive = harbor_cohorts._fixture_archive({"fixture.txt": FixtureFile(b"fixture\n", 0o644, None)})
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        assert package.getmember("fixture.txt").mtime == harbor_cohorts.FIXTURE_MTIME


@pytest.mark.parametrize("release", RELEASES, ids=lambda release: release.dataset)
def test_the_staged_package_archive_reads_back_as_one_task(release, tmp_path):
    """``HarborRepoSource`` writes one reproducible archive per task directory, which the reader yields."""
    directory = tmp_path / "tasks" / "task_000010"
    directory.mkdir(parents=True)
    for name, content in PACKAGE.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    staged = tmp_path / "tasks" / "task_000010.tar.gz"
    staged.write_bytes(package_archive(directory))

    source = fineenvs_repo2rlenv._release(release)
    rows = list(source.config.source.read(StoragePath(str(staged)), ConversionContext({}, None)))

    assert [row["name"] for row in rows] == ["task_000010"]
    assert converted_task(source.config, rows[0]).context.events[0].content == PACKAGE["instruction.md"]


def test_apache_releases_pass_the_license_policy():
    for source in fineenvs_repo2rlenv.sources():
        if source.info.id not in APACHE_IDS:
            continue
        source.require_license()
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_mixed_source_releases_are_held_for_license_review():
    for source in fineenvs_repo2rlenv.sources():
        if source.info.id not in MIXED_IDS:
            continue
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.UNKNOWN
        assert check_license(receipt).verdict is not LicenseCheckVerdict.PASS
        with pytest.raises(ValueError, match="blocks ingest"):
            source.require_license()


def test_repaired_mixed_releases_record_per_item_evidence_and_the_exception_decision():
    for source in fineenvs_repo2rlenv.sources():
        if source.info.id not in REPAIRED_MIXED_IDS:
            continue
        receipt = source.info.license_receipt
        assert receipt is not None
        assert "other" in receipt.license_ids
        assert {"apache-2.0", "mit"} & set(receipt.license_ids)
        assert any(item.kind == "task_license_file" and item.license_ids for item in receipt.evidence)
        assert any(decision.kind.value == "exception" and decision.approved for decision in receipt.decisions)
        check = check_license(receipt)
        assert check.verdict is not LicenseCheckVerdict.PASS
        assert check.rule_id.value in {"E1", "E2"}
        source.require_license()


def test_p1_releases_project_to_the_canonical_rlvr_source_type():
    sources = {source.info.id: source for source in fineenvs_repo2rlenv.sources()}
    assert P1_IDS <= set(sources)
    for source_id in P1_IDS:
        source = sources[source_id]
        assert source.declaration.type == "RLVR", source_id
        assert source.declaration.status == "Available", source_id
        source.require_license()


def test_the_scaler_negative_control_submits_an_empty_workspace_for_minus_one():
    source = _source("repo2rlenv-scaler")
    controls = source.config.controls
    assert controls is not None
    assert controls.negative is not None and controls.negative_reward is not None
    assert controls.negative(None).files == {}
    assert controls.negative_reward(None) == -1.0


def test_a_repo2rlenv_egress_guard_keeps_host_pins_as_environment_setup(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = _source("repo2rlenv-pr-runtime")
    package = {
        **PACKAGE,
        "environment/docker-compose.yaml": (
            "services:\n  main:\n    extra_hosts:\n      - 'pypi.org:0.0.0.0'\n      - 'github.com:0.0.0.0'\n"
        ),
    }
    task = converted_task(source.config, package_row(package))
    assert task.environment_requirements.docker_build is None
    assert task.environment_requirements.docker_image == f"python:3.12-slim@{DIGEST}"
    assert any(
        "printf '%s\\n' '0.0.0.0 pypi.org' '0.0.0.0 github.com' >> /etc/hosts" in command
        for command in task.environment_requirements.setup_commands
    )
    assert task.environment_requirements.network is NetworkPolicy.ALLOW


def test_programgen_drops_only_the_known_compose_hardening(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = _source("repo2rlenv-programgen")
    package = {
        **PACKAGE,
        "environment/docker-compose.yaml": (
            "services:\n  main:\n    cap_drop:\n    - NET_RAW\n    - NET_ADMIN\n"
            "    security_opt:\n    - no-new-privileges:true\n"
        ),
    }
    task = converted_task(source.config, package_row(package))
    assert task.environment_requirements.docker_build is None

    surprising = {
        **PACKAGE,
        "environment/docker-compose.yaml": "services:\n  main:\n    cap_drop:\n    - ALL\n",
    }
    rejection = convert_row(source.config, package_row(surprising))
    assert isinstance(rejection, ImportRejection)
    assert rejection.kind.value == "unsupported"


def test_programgen_keeps_schema_1_3_network_mode_over_the_legacy_allow_internet(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = _source("repo2rlenv-programgen")
    package = {
        **PACKAGE,
        "task.toml": (
            'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\nenvironment_mode = "shared"\n'
            'network_mode = "no-network"\n\n'
            '[agent]\ntimeout_sec = 30.0\nnetwork_mode = "no-network"\n\n'
            '[environment]\nworkdir = "/workspace"\nallow_internet = false\nnetwork_mode = "public"\n'
        ),
    }
    task = converted_task(source.config, package_row(package))
    assert task.environment_requirements.network is NetworkPolicy.DENY


def test_a_separate_verifier_dockerfile_lowers_onto_its_shared_base_plus_overlay(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = _source("repo2rlenv-scaler")
    package = {
        **PACKAGE,
        "task.toml": (
            'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\nenvironment_mode = "separate"\n\n'
            '[verifier.environment]\ncpus = 1\nmemory_mb = 2048\nnetwork_mode = "no-network"\n\n'
            '[agent]\ntimeout_sec = 30.0\n\n[environment]\nworkdir = "/workspace"\n'
        ),
        "tests/Dockerfile": "FROM python:3.12-slim\nWORKDIR /tests\nRUN echo verifier\n",
    }
    task = converted_task(source.config, package_row(package))
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    agent = task.environment_requirements
    grader = task.grader.placement.environment
    assert agent.docker_image == f"python:3.12-slim@{DIGEST}" and agent.docker_build is None
    assert grader.docker_image == f"python:3.12-slim@{DIGEST}" and grader.docker_build is None
    assert grader.setup_commands[0].startswith(f"sh {SETUP_ROOT}/{fineenvs_repo2rlenv.VERIFIER_OVERLAY_SCRIPT}")
    assert (grader.cpus, grader.memory_mb, grader.storage_mb) == (
        harbor_cohorts.NORMALIZED_CPUS,
        harbor_cohorts.NORMALIZED_MEMORY_MB,
        harbor_cohorts.NORMALIZED_STORAGE_MB,
    )
