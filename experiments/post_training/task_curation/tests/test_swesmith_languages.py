# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import shlex
import subprocess
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ArtifactKind, GraderMachine, ScriptGrader, Source, TaskSpec, VerifierArtifact
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import GotestSpec, JunitSpec, parse_spec
from verifyit.spec import TestIdMatching as Matching

from experiments.post_training.task_curation.datasets.swesmith import languages
from experiments.post_training.task_curation.datasets.swesmith.languages import (
    BUG_COMMIT_RECORD,
    GO_TEST_PATH,
    JAVA_TEST_PATH,
    VERIFIER_SCRIPT,
    VERIFIER_SPEC,
    checkout_command,
    convert_go,
    convert_java,
    golden_fix,
    restore_command,
    sources,
)
from experiments.post_training.task_curation.datasets.swesmith.profiles import GO_TEST, JAVA_PROFILES

MUTATION_PATCH = "--- a/core/src/main/java/x.java\n+++ b/core/src/main/java/x.java\n@@ -1 +1 @@\n-a\n+b\n"
INSTANCE = "Anuken__Mindustry.2ad41a90.func_pm_bool_negate__2cp74egv"
JAVA_IMAGE = "swebench/swesmith.x86_64.anuken_1776_mindustry.2ad41a90"
GO_INSTANCE = "go-zoo__bone.31c3a0bb.lm_modify__16lnsk2c"
GO_IMAGE = "swebench/swesmith.x86_64.go-zoo_1776_bone.31c3a0bb"
DIGEST = "sha256:" + "0" * 64
JAVA_COMMAND = JAVA_PROFILES["anuken/mindustry@2ad41a90"].command


def _row(language: str = "java", **overrides) -> RawRow:
    data = {
        "instance_id": INSTANCE,
        "patch": MUTATION_PATCH,
        "FAIL_TO_PASS": ["ApplicationTests.saveLoad()", "ApplicationTests.[1] null"],
        "PASS_TO_PASS": ["power.DirectConsumerTests.noPowerRequestedWithNoItems()"],
        "image_name": JAVA_IMAGE,
        "repo": "swesmith/Anuken__Mindustry.2ad41a90",
        "problem_statement": "Loading a save throws SaveIO$SaveException.",
    }
    if language == "go":
        data.update(
            instance_id=GO_INSTANCE,
            FAIL_TO_PASS=["TestStaticFile"],
            PASS_TO_PASS=["TestRouting"],
            image_name=GO_IMAGE,
            repo="swesmith/go-zoo__bone.31c3a0bb",
            problem_statement="",
        )
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


@pytest.fixture(autouse=True)
def pinned_image(monkeypatch):
    monkeypatch.setattr(languages, "image_digest", lambda reference: DIGEST)


def _convert(language: str, row: RawRow) -> TaskSpec:
    return (
        convert_java(row, ConversionContext({}, None))
        if language == "java"
        else convert_go(row, ConversionContext({}, None))
    )


def _resource(task: TaskSpec, path: str) -> bytes:
    return resource_bytes(next(resource for resource in task.resources.verifier if resource.path == path))


def test_java_task_runs_on_the_released_image_in_the_checkout():
    task = _convert("java", _row())

    environment = task.environment_requirements
    assert environment.docker_image == f"docker.io/{JAVA_IMAGE}@{DIGEST}"
    assert environment.working_directory == "/testbed"


def test_setup_leaves_the_agent_on_the_bug_commit_that_still_carries_the_tests(tmp_path):
    repository, instance = _instance_repository(tmp_path)
    bug = _git(repository, "rev-parse", "HEAD~1").strip()
    assert not (repository / "core/src/test/java/ApplicationTests.java").exists()

    subprocess.run(
        ("bash", "-c", checkout_command(instance, workdir=str(repository))),
        check=True,
        capture_output=True,
        env={"GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "PATH": "/usr/bin:/bin"},
    )

    assert _git(repository, "rev-parse", "HEAD").strip() == bug
    assert (repository / "core/src/test/java/ApplicationTests.java").is_file()
    record = Path(_git(repository, "rev-parse", "--absolute-git-dir").strip()) / BUG_COMMIT_RECORD
    assert record.read_text().strip() == bug


def test_the_grader_copies_the_tree_into_a_fresh_machine_built_from_the_released_image():
    task = _convert("java", _row())

    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("bash", "/tests/test.sh")
    assert task.grader.timeout == languages.VERIFIER_TIMEOUT
    placement = task.grader.placement
    assert isinstance(placement, GraderMachine)
    assert placement.artifacts == (VerifierArtifact(source="/testbed", target="/testbed", kind=ArtifactKind.DIRECTORY),)
    build = placement.environment.docker_build
    assert build is not None
    dockerfile = resource_bytes(next(resource for resource in build.files if resource.path == "Dockerfile")).decode()
    assert dockerfile.startswith(f"FROM docker.io/{JAVA_IMAGE}@{DIGEST}\n")
    assert "verifyit" in dockerfile


def test_the_verifier_grades_the_released_java_ids_by_name_in_a_restored_tree():
    task = _convert("java", _row())

    spec = parse_spec(_resource(task, VERIFIER_SPEC).decode())
    assert isinstance(spec, JunitSpec)
    assert spec.command == f"bash -c {shlex.quote(JAVA_COMMAND)}"
    assert spec.must_pass == ("ApplicationTests.saveLoad()", "ApplicationTests.[1] null")
    assert spec.must_not_break == ("power.DirectConsumerTests.noPowerRequestedWithNoItems()",)
    assert spec.id_matching is Matching.NAME_ONLY
    assert spec.report == "**/TEST-*.xml"
    assert spec.workspace == "/testbed"
    assert spec.setup == restore_command(JAVA_TEST_PATH)
    assert spec.setup != restore_command(GO_TEST_PATH)


def test_the_go_verifier_runs_the_released_suite_and_grades_bare_test_names():
    task = _convert("go", _row("go"))

    spec = parse_spec(_resource(task, VERIFIER_SPEC).decode())
    assert isinstance(spec, GotestSpec)
    assert " ".join(("go", "test", *spec.args, *spec.packages)) == GO_TEST
    assert spec.must_pass == ("TestStaticFile",)
    assert spec.must_not_break == ("TestRouting",)
    assert spec.id_matching is Matching.NAME_ONLY
    assert spec.setup == restore_command(GO_TEST_PATH)
    assert spec.setup != restore_command(JAVA_TEST_PATH)


def test_the_verifier_carries_the_runner_script_and_the_bug_patch():
    task = _convert("java", _row())

    assert {resource.path for resource in task.resources.verifier} == {VERIFIER_SPEC, VERIFIER_SCRIPT, "config.json"}
    assert json.loads(_resource(task, "config.json")) == {"workdir": "/testbed", "bug_patch": MUTATION_PATCH}
    assert _resource(task, VERIFIER_SCRIPT).decode().startswith("#!/bin/bash\n")


def test_the_instruction_states_the_bug_report_the_released_ids_and_the_command():
    prompt = _convert("java", _row()).context.events[0].content
    assert "Loading a save throws SaveIO$SaveException." in prompt
    assert "ApplicationTests.saveLoad()" in prompt
    assert "ApplicationTests.[1] null" in prompt
    assert JAVA_COMMAND in prompt


def test_a_go_row_without_issue_text_is_still_a_test_driven_task():
    task = _convert("go", _row("go"))
    assert task.labels["issue_text"] == "absent"
    prompt = task.context.events[0].content
    assert "loading a save" not in prompt.lower()
    assert "TestStaticFile" in prompt


def test_a_row_the_release_cannot_grade_is_a_source_defect():
    unlisted = _convert("java", _row(repo="swesmith/Nobody__Nowhere.deadbeef"))
    assert isinstance(unlisted, ImportRejection) and unlisted.reason == "unlisted_repository"
    no_target = _convert("go", _row("go", FAIL_TO_PASS=[]))
    assert isinstance(no_target, ImportRejection) and no_target.reason == "no_fail_to_pass"
    blank_id = _convert("go", _row("go", PASS_TO_PASS=["TestRouting", " "]))
    assert isinstance(blank_id, ImportRejection) and blank_id.reason == "malformed_pass_to_pass"
    no_mutation = _convert("java", _row(patch="  "))
    assert isinstance(no_mutation, ImportRejection) and no_mutation.reason == "missing_mutation_patch"


def test_a_go_row_grades_its_tests_and_drops_the_packages_own_fail_line():
    task = _convert(
        "go",
        _row(
            "go",
            FAIL_TO_PASS=["TestStaticFile", "TestLookup/module github.com/x/y", "go-zoo/bone"],
            PASS_TO_PASS=["TestRouting", "github.com/go-zoo/bone/router", "go-zoo/bone/router.TestAdd/case"],
        ),
    )

    spec = parse_spec(_resource(task, VERIFIER_SPEC).decode())
    assert spec.must_pass == ("TestStaticFile", "TestLookup/module github.com/x/y")
    assert spec.must_not_break == ("TestRouting", "go-zoo/bone/router.TestAdd/case")


def test_a_go_row_the_release_lists_only_a_package_for_is_a_source_defect():
    package_only = _convert("go", _row("go", FAIL_TO_PASS=["gorm.io/gorm/callbacks"]))
    assert isinstance(package_only, ImportRejection) and package_only.reason == "no_fail_to_pass"


def test_golden_control_reverses_the_released_mutation(tmp_path):
    command = golden_fix(_convert("java", _row()))
    assert command is not None
    repository = tmp_path / "repo"
    target = repository / "core/src/main/java/x.java"
    target.parent.mkdir(parents=True)
    target.write_text("b\n")
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "mutation")

    subprocess.run(
        ("bash", "-c", command.command.replace("/testbed", str(repository))),
        check=True,
        capture_output=True,
    )

    assert target.read_text() == "a\n"


def test_each_source_pins_its_receipt_to_the_payload_the_recipe_downloads():
    java, go = sources()
    assert [java.info.id, go.info.id] == ["SWE-bench:SWE-smith-java/train", "SWE-bench:SWE-smith-go/train"]
    for source in (java, go):
        receipt = source.info.license_receipt
        assert receipt is not None and receipt.classification is LicenseClass.PERMISSIVE
        assert (receipt.dataset_id, receipt.revision) == (source.config.source.repo, source.config.source.revision)
        source.require_license()


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ("git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _instance_repository(tmp_path: Path) -> tuple[Path, str]:
    """A checkout whose bug commit carries the tests and whose instance tip removes them."""
    repository = tmp_path / "repo"
    tests = repository / "core/src/test/java"
    tests.mkdir(parents=True)
    (repository / "core/src/main/java").mkdir(parents=True)
    (repository / "core/src/main/java/Main.java").write_text("class Main {}\n")
    (tests / "ApplicationTests.java").write_text("class ApplicationTests {}\n")
    (tests / "LegacyTests.java").write_text("class LegacyTests {}\n")
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "bug")
    _git(repository, "checkout", "--quiet", "-b", INSTANCE)
    (tests / "ApplicationTests.java").unlink()
    (tests / "LegacyTests.java").unlink()
    _git(repository, "commit", "--quiet", "-am", "remove the tests")
    return repository, INSTANCE


def test_the_restore_puts_the_bug_commits_tests_back_and_drops_added_ones(tmp_path):
    repository, instance = _instance_repository(tmp_path)
    git_environment = {"GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "PATH": "/usr/bin:/bin"}
    subprocess.run(
        ("bash", "-c", checkout_command(instance, workdir=str(repository))),
        check=True,
        capture_output=True,
        env=git_environment,
    )
    tests = repository / "core/src/test/java"
    (tests / "ApplicationTests.java").write_text("class ApplicationTests { static int x = 1; }\n")
    (tests / "ExtraTests.java").write_text("class ExtraTests {}\n")

    subprocess.run(
        ("bash", "-c", restore_command(JAVA_TEST_PATH, workdir=str(repository))),
        check=True,
        capture_output=True,
        env=git_environment,
    )

    assert (tests / "ApplicationTests.java").read_text() == "class ApplicationTests {}\n"
    assert (tests / "LegacyTests.java").is_file()
    assert not (tests / "ExtraTests.java").exists()
