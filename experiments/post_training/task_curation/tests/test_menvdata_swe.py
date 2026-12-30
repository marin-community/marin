# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AnswerType, ArtifactKind, GraderMachine, ScriptGrader, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import menvdata_swe
from experiments.post_training.task_curation.datasets.menvdata_swe import (
    BANNED_REPOS,
    COHORT_DOCUMENT,
    OVERLAP_INSTANCES,
    convert,
    sources,
)

BASE_COMMIT = "e7afd998f9ce3e6dfaa5e6534f779cab6a1c5a7b"
PROBLEM = "The async connect callback drops the context on a failed poll."
EVAL_SCRIPT = """#!/bin/bash
set -euxo pipefail
cd "$MENV_WORKDIR"/testbed
git checkout -- .
exit 0
"""
TEST_PATCH = "diff --git a/test.c b/test.c\n--- a/test.c\n+++ b/test.c\n@@ -1 +1 @@\n-old\n+new\n"
GOLD_PATCH = "diff --git a/src/a.c b/src/a.c\n--- a/src/a.c\n+++ b/src/a.c\n@@ -1 +1 @@\n-broken\n+fixed\n"


def _retained_id(language: str = "C") -> str:
    return sorted(COHORT_DOCUMENT["candidate_instance_ids"][language])[0]


def _cohort_language(instance: str) -> tuple[str, str]:
    for language, instances in COHORT_DOCUMENT["candidate_instance_ids"].items():
        if instance in instances:
            return instance, language
    raise AssertionError(f"{instance} is not a candidate id")


LOCKED_DIGEST = "sha256:" + "1" * 64


@pytest.fixture(autouse=True)
def locked_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the committed digest lock, which is filled where Docker Hub resolves."""
    monkeypatch.setattr(menvdata_swe, "IMAGES", {"mcatwj/swe-images-c:fixture-pr-1": LOCKED_DIGEST})


def _image() -> str:
    return "mcatwj/swe-images-c:fixture-pr-1"


def _row(language: str = "C", **overrides: Any) -> RawRow:
    known = language if language in COHORT_DOCUMENT["candidate_instance_ids"] else "C"
    data: dict[str, Any] = {
        "instance_id": _retained_id(known),
        "repo": "redis/hiredis",
        "base_commit": BASE_COMMIT,
        "pull_number": 1087,
        "language": language,
        "problem_statement": PROBLEM,
        "test_patch": TEST_PATCH,
        "eval_script": EVAL_SCRIPT,
        "patch": GOLD_PATCH,
        "image_name": _image().removeprefix("mcatwj/"),
    }
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _task(language: str = "C", **overrides: Any):
    task = convert(_row(language, **overrides), ConversionContext({}, None))
    assert not isinstance(task, ImportRejection), task
    return task


def _resources(task) -> dict[str, bytes]:
    return {item.path: resource_bytes(item) for item in (*task.resources.verifier, *task.resources.oracle)}


def test_conversion_binds_the_rows_image_digest_and_workspace_patch_path():
    task = _task()
    assert task.id == _retained_id("C")
    assert task.environment_requirements.docker_image == f"{_image()}@{LOCKED_DIGEST}"
    assert task.answer_type is AnswerType.WORKSPACE_STATE
    assert task.output_paths == (menvdata_swe.SUBMISSION_PATH,)
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("bash", "/tests/evaluate.sh", menvdata_swe.SUBMISSION_PATH)
    assert task.grader.timeout == menvdata_swe.GRADER_TIMEOUT
    assert task.grader.reward.kind == "exit_code"
    assert isinstance(task.grader.placement, GraderMachine)
    assert [command.argv[0] for command in task.grader.placement.collect] == ["sh"]
    assert [(artifact.source, artifact.target, artifact.kind) for artifact in task.grader.placement.artifacts] == [
        (menvdata_swe.SUBMISSION_PATH, menvdata_swe.SUBMISSION_PATH, ArtifactKind.FILE)
    ]


def test_conversion_sizes_both_machines_explicitly():
    task = _task()
    requirements = task.environment_requirements
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (
        menvdata_swe.CPUS,
        menvdata_swe.MEMORY_MB,
        menvdata_swe.STORAGE_MB,
    )
    assert requirements.network is NetworkPolicy.DENY
    grader_environment = task.grader.placement.environment
    assert (grader_environment.cpus, grader_environment.memory_mb, grader_environment.storage_mb) == (
        menvdata_swe.CPUS,
        menvdata_swe.MEMORY_MB,
        menvdata_swe.STORAGE_MB,
    )
    assert task.labels["startup_timeout"] == str(int(menvdata_swe.STARTUP_TIMEOUT))
    assert task.labels["turn_timeout"] == str(int(menvdata_swe.TURN_TIMEOUT))


def test_conversion_carries_the_rows_own_evaluation_script_and_test_patch():
    task = _task()
    resources = _resources(task)
    assert resources["row_eval.sh"].decode() == EVAL_SCRIPT
    assert resources["test_patch.diff"].decode() == TEST_PATCH
    assert resources["solution/gold.patch"].decode() == GOLD_PATCH
    assert "@@EVAL@@" not in resources["evaluate.sh"].decode()
    assert menvdata_swe.golden_control(task).files == {menvdata_swe.SUBMISSION_PATH: GOLD_PATCH.encode()}


def test_conversion_starts_the_tree_at_the_rows_base_commit():
    task = _task()
    setup = task.environment_requirements.setup_commands
    assert f"git -C {menvdata_swe.WORKDIR} reset --hard {BASE_COMMIT}" in setup
    assert f"git -C {menvdata_swe.WORKDIR} update-ref {menvdata_swe.BASE_REF} HEAD" in setup


def test_conversion_rejects_an_id_outside_the_candidate_cohort():
    rejection = convert(_row(instance_id="nobody__nothing-1"), ConversionContext({}, None))
    assert isinstance(rejection, ImportRejection)
    assert rejection.kind is ImportFailureKind.UNSUPPORTED
    assert rejection.reason == "outside_candidate_cohort"


def test_conversion_rejects_a_banned_repository():
    banned = sorted(BANNED_REPOS)[0]
    repo = banned.rsplit("@", 1)[0]
    rejection = convert(_row(repo=repo), ConversionContext({}, None))
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "license_banned_repo"
    assert BANNED_REPOS[banned]


def test_conversion_rejects_a_cross_source_duplicate():
    instance, language = _cohort_language(sorted(OVERLAP_INSTANCES)[0])
    rejection = convert(_row(language=language, instance_id=instance), ConversionContext({}, None))
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "cross_source_duplicate"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"base_commit": "not-a-commit"}, "malformed_menvdata_row"),
        ({"problem_statement": "  "}, "malformed_menvdata_row"),
        ({"test_patch": ""}, "malformed_menvdata_row"),
        ({"eval_script": ""}, "malformed_menvdata_row"),
        ({"patch": ""}, "malformed_menvdata_row"),
        ({"image_name": "mcatwj/swe-images-c:not-in-the-lock"}, "malformed_menvdata_row"),
        ({"language": "COBOL"}, "unknown_language"),
    ],
)
def test_a_defective_row_is_rejected_with_its_reason(overrides, reason):
    rejection = convert(_row(**overrides), ConversionContext({}, None))
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == reason


def test_the_declaration_registers_one_training_source():
    (source,) = sources()
    assert source.info.id == menvdata_swe.SOURCE_ID
    assert source.info.task_format is menvdata_swe.TaskFormat.TASKCOMPENDIUM
    assert source.config.name == "menvdata-swe"
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt.dataset_id == menvdata_swe.REPO
    assert receipt.revision == menvdata_swe.REVISION
    assert [evidence.license_ids for evidence in receipt.evidence] == [["apache-2.0"]]
    excluded = menvdata_swe.BANNED_INSTANCES | menvdata_swe.OVERLAP_INSTANCES | menvdata_swe.UNAVAILABLE_INSTANCES
    assert menvdata_swe.RETAINED == menvdata_swe.COHORT - excluded


@pytest.fixture
def fixture_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "testbed"
    repository.mkdir()
    (repository / "src").mkdir()
    (repository / "src" / "a.c").write_text("broken\n")
    for command in (
        ("git", "init", "-q"),
        ("git", "config", "user.name", "Fixture"),
        ("git", "config", "user.email", "fixture@example.test"),
        ("git", "add", "."),
        ("git", "commit", "-qm", "base"),
    ):
        subprocess.run(command, cwd=repository, check=True, capture_output=True)
    return repository


def _stage(
    tmp_path: Path, *, row_script: str = 'grep -q fixed src/a.c\necho "the fix is present"\n'
) -> tuple[Path, Path]:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "row_eval.sh").write_text(row_script)
    script = tests / "evaluate.sh"
    script.write_bytes(menvdata_swe.EVAL_SCRIPT.read_bytes())
    return tests, script


def _model_patch(tmp_path: Path, before: str = "broken", after: str = "fixed") -> Path:
    patch = tmp_path / "model.patch"
    patch.write_text(
        "diff --git a/src/a.c b/src/a.c\n--- a/src/a.c\n+++ b/src/a.c\n" f"@@ -1 +1 @@\n-{before}\n+{after}\n"
    )
    return patch


def _run_grader(tmp_path: Path, repository: Path, tests: Path, script: Path, patch: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(script), str(patch)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "MENV_WORKDIR": str(repository),
            "MENV_TESTS": str(tests),
            "MENV_LOG": str(tmp_path / "log.txt"),
        },
    )


def test_the_rendered_grader_passes_when_the_row_script_passes(tmp_path, fixture_repository):
    tests, script = _stage(tmp_path)
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (fixture_repository / "src" / "a.c").read_text() == "fixed\n"
    assert "the fix is present" in result.stdout


def test_the_rendered_grader_fails_when_the_row_script_fails(tmp_path, fixture_repository):
    tests, script = _stage(tmp_path, row_script="exit 3\n")
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode == 3


def test_the_rendered_grader_fails_when_the_submitted_patch_does_not_apply(tmp_path, fixture_repository):
    tests, script = _stage(tmp_path)
    patch = tmp_path / "model.patch"
    patch.write_text(
        "diff --git a/src/absent.c b/src/absent.c\n--- a/src/absent.c\n+++ b/src/absent.c\n@@ -1 +1 @@\n-x\n+y\n"
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, patch)
    assert result.returncode != 0
    assert "the submitted patch does not apply" in result.stderr


def test_the_rendered_grader_fails_on_an_empty_submission(tmp_path, fixture_repository):
    tests, script = _stage(tmp_path)
    patch = tmp_path / "empty.patch"
    patch.write_bytes(b"")
    result = _run_grader(tmp_path, fixture_repository, tests, script, patch)
    assert result.returncode != 0
    assert "the submitted patch is empty" in result.stderr


def test_collect_takes_the_agents_changes_and_not_the_images_own_output(tmp_path, fixture_repository):
    preexisting = tmp_path / "preexisting.txt"
    (fixture_repository / "build-output.log").write_text("from the image build\n")
    preexisting.write_text("build-output.log\n")
    (fixture_repository / "src" / "a.c").write_text("fixed\n")
    (fixture_repository / "src" / "added.c").write_text("added\n")
    patch = tmp_path / "model.patch"
    script = menvdata_swe.COLLECT_PATCH.replace(menvdata_swe.PREEXISTING_UNTRACKED, str(preexisting))
    result = subprocess.run(
        ("bash", "-c", script, "collect-patch", str(patch), "HEAD"),
        cwd=fixture_repository,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    collected = patch.read_text()
    assert "src/a.c" in collected and "src/added.c" in collected
    assert "build-output.log" not in collected


def test_the_cohort_lists_each_candidate_once_and_keeps_its_exclusions_inside_it():
    languages = COHORT_DOCUMENT["candidate_instance_ids"]
    ids = [instance for instances in languages.values() for instance in instances]
    assert len(ids) == len(set(ids))
    assert set(languages) == set(menvdata_swe.LANGUAGE_SLUGS)
    cohort = set(ids)
    assert menvdata_swe.BANNED_INSTANCES <= cohort
    assert menvdata_swe.OVERLAP_INSTANCES <= cohort
    assert menvdata_swe.UNAVAILABLE_INSTANCES <= cohort
    excluded = (
        menvdata_swe.BANNED_INSTANCES | menvdata_swe.OVERLAP_INSTANCES | menvdata_swe.UNAVAILABLE_INSTANCES
    )
    assert menvdata_swe.RETAINED == cohort - excluded
    assert menvdata_swe.RETAINED.isdisjoint(menvdata_swe.BANNED_INSTANCES | menvdata_swe.OVERLAP_INSTANCES)
