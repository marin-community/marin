# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 terminal and SWE Harbor declarations lower their task directories through the Harbor importer."""

from collections.abc import Mapping

import pytest
from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.pipeline.models import ImportRejection, IntendedUse

from experiments.post_training.task_curation.datasets import harbor_cohorts, terminal_p1
from experiments.post_training.task_curation.datasets.terminal_p1 import (
    ENDLESS_TERMINALS_REVISION,
    LEGOFLOW_SWE_REVISION,
    SETA_ENV_REVISION,
)
from experiments.post_training.task_curation.environment_fidelity import SETUP_ROOT
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar

DIGEST = "sha256:" + "a" * 64

ENDLESS_PACKAGE = {
    "instruction.md": "Harden the sshd config.\n",
    "task.toml": (
        'version = "0.1"\n\n[metadata]\ncategory = "programming"\n\n[verifier]\ntimeout_sec = 300.0\n\n'
        "[agent]\ntimeout_sec = 300.0\n\n[environment]\nbuild_timeout_sec = 600.0\ncpus = 1\n"
        "memory_mb = 2048\nstorage_mb = 10240\n"
    ),
    "environment/Dockerfile": "FROM ubuntu:22.04\nWORKDIR /home/user\nRUN mkdir -p /home/user\n",
    "tests/test.sh": "#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}

LEGOFLOW_PACKAGE = {
    "instruction.md": "Fix the bug in the repository.\n",
    "task.toml": (
        'version = "1.0"\n\n[metadata]\ncategory = "bugfix"\n\n[verifier]\ntimeout_sec = 600.0\n\n'
        "[agent]\ntimeout_sec = 600.0\n\n[environment]\nbuild_timeout_sec = 600.0\ncpus = 1\n"
        "memory_mb = 2048\nstorage_mb = 10240\ngpus = 0\nallow_internet = true\n"
    ),
    "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /app\nCOPY bug.patch /tmp/bug.patch\n",
    "environment/bug.patch": "diff --git a/x b/x\n",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/bash\npatch -p1 < /solution/fix.patch\n",
    "solution/fix.patch": "diff --git a/x b/x\n",
}

SETA_PACKAGE = {
    "instruction.md": "Create a package inventory.\n",
    "task.toml": (
        'version = "1.0"\n\n[metadata]\ncategory = "software-engineering"\n\n[verifier]\ntimeout_sec = 360.0\n\n'
        "[agent]\ntimeout_sec = 360.0\n\n[environment]\nbuild_timeout_sec = 600.0\ncpus = 1\n"
        'memory = "2G"\nstorage = "10G"\n'
    ),
    "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /workspace\n",
    "tests/test.sh": "#!/bin/bash\nexit 0\n",
    "solution/solve.sh": "#!/bin/bash\nexit 0\n",
    ".DS_Store": "junk",
}


def package_row(files: Mapping[str, str], name: str = "task_000010") -> dict:
    return {
        "name": name,
        "archive": pack_tar(
            {name: (content.encode(), 0o755 if name.endswith(".sh") else 0o644) for name, content in files.items()}
        ),
    }


def test_the_four_sources_declare_pinned_runnable_harbor_recipes():
    sources = {source.info.id: source for source in terminal_p1.sources()}
    assert sorted(sources) == [
        "Lego-X:LegoFlow-SWE",
        "camel-ai:SETA-Env/SETA_Evolve",
        "camel-ai:SETA-Env/SETA_Synth",
        "obiwan96:endless-terminals",
    ]
    expected_pins = {
        "obiwan96:endless-terminals": ("obiwan96/endless-terminals", ENDLESS_TERMINALS_REVISION, ""),
        "Lego-X:LegoFlow-SWE": ("Lego-X/LegoFlow-SWE", LEGOFLOW_SWE_REVISION, "tasks"),
        "camel-ai:SETA-Env/SETA_Synth": ("camel-ai/SETA-Env", SETA_ENV_REVISION, "SETA_Synth"),
        "camel-ai:SETA-Env/SETA_Evolve": ("camel-ai/SETA-Env", SETA_ENV_REVISION, "SETA_Evolve"),
    }
    for source_id, source in sources.items():
        dataset, revision, root = expected_pins[source_id]
        assert source.config.intended_use is IntendedUse.TRAIN
        assert source.declaration.type == "RLVR"
        assert source.config.source.repo == dataset
        assert source.config.source.revision == revision
        assert source.config.source.root == root
        assert source.config.web_hosts == harbor_cohorts.REGISTRY_HOSTS


def test_every_source_license_passes_the_permissive_gate():
    for source in terminal_p1.sources():
        source.require_license()
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
    endless = terminal_p1.endless_terminals_license()
    assert any(decision.kind.value == "exception" for decision in endless.decisions)


def test_endless_terminals_relabels_schema_0_1_and_lowers_onto_a_shared_base(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = next(item for item in terminal_p1.sources() if item.info.id == "obiwan96:endless-terminals")
    task = converted_task(source.config, package_row(ENDLESS_PACKAGE))
    assert task.context.events[0].content == ENDLESS_PACKAGE["instruction.md"]
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"ubuntu:22.04@{DIGEST}"
    assert requirements.setup_commands[0] == f"sh {SETUP_ROOT}/{harbor_cohorts.OVERLAY_SCRIPT}"


def test_legoflow_swe_lowers_its_task_directory_package(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = next(item for item in terminal_p1.sources() if item.info.id == "Lego-X:LegoFlow-SWE")
    task = converted_task(source.config, package_row(LEGOFLOW_PACKAGE))
    assert task.context.events[0].content == LEGOFLOW_PACKAGE["instruction.md"]
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"ubuntu:24.04@{DIGEST}"


def test_unresolvable_task_image_becomes_a_row_rejection(monkeypatch):
    def fail(_reference: str) -> str:
        raise RuntimeError("Cannot resolve image 'missing:latest'")

    monkeypatch.setattr(harbor_cohorts, "image_digest", fail)
    source = next(item for item in terminal_p1.sources() if item.info.id == "Lego-X:LegoFlow-SWE")
    result = convert_row(source.config, package_row(LEGOFLOW_PACKAGE))
    assert isinstance(result, ImportRejection)
    assert result.reason == "unresolvable_image"


@pytest.mark.parametrize("subset", terminal_p1.SETA_ENV_SUBSETS)
def test_seta_env_lowers_its_package_and_drops_ds_store(monkeypatch, subset, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    source = next(item for item in terminal_p1.sources() if item.info.id == f"camel-ai:SETA-Env/{subset}")
    task = converted_task(source.config, package_row(SETA_PACKAGE))
    assert task.context.events[0].content == SETA_PACKAGE["instruction.md"]
    assert task.environment_requirements.docker_image == f"ubuntu:24.04@{DIGEST}"
    directory = tmp_path / "pkg"
    directory.mkdir()
    (directory / ".DS_Store").write_text("junk")
    terminal_p1.prepare_seta_env(directory)
    assert not (directory / ".DS_Store").exists()
