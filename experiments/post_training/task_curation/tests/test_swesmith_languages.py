# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import tempfile
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import AgentMachine, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import swesmith_languages
from experiments.post_training.task_curation.datasets.swesmith_languages import (
    convert_go,
    convert_java,
    golden_fix,
    sources,
)

MUTATION_PATCH = "--- a/core/src/main/java/x.java\n+++ b/core/src/main/java/x.java\n@@ -1 +1 @@\n-a\n+b\n"
INSTANCE = "Anuken__Mindustry.2ad41a90.func_pm_bool_negate__2cp74egv"
GO_INSTANCE = "go-zoo__bone.31c3a0bb.lm_modify__16lnsk2c"


def _row(language: str = "java", **overrides) -> RawRow:
    data = {
        "instance_id": INSTANCE,
        "patch": MUTATION_PATCH,
        "FAIL_TO_PASS": ["ApplicationTests.saveLoad()", "ApplicationTests.[1] null"],
        "PASS_TO_PASS": ["power.DirectConsumerTests.noPowerRequestedWithNoItems()"],
        "image_name": "swebench/swesmith.x86_64.anuken_1776_mindustry.2ad41a90",
        "repo": "swesmith/Anuken__Mindustry.2ad41a90",
        "problem_statement": "Loading a save throws SaveIO$SaveException.",
    }
    if language == "go":
        data.update(
            instance_id=GO_INSTANCE,
            FAIL_TO_PASS=["TestStaticFile"],
            PASS_TO_PASS=["TestRouting"],
            image_name="swebench/swesmith.x86_64.go-zoo_1776_bone.31c3a0bb",
            repo="swesmith/go-zoo__bone.31c3a0bb",
            problem_statement="",
        )
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


@pytest.fixture(autouse=True)
def pinned_image(monkeypatch):
    digest = "sha256:" + "0" * 64
    monkeypatch.setattr(swesmith_languages, "_image_digest", lambda reference: digest)


def _convert(language: str, row: RawRow) -> TaskSpec:
    return (
        convert_java(row, ConversionContext({}, None))
        if language == "java"
        else convert_go(row, ConversionContext({}, None))
    )


def test_java_task_runs_on_the_released_image_with_the_repository_suite():
    task = _convert("java", _row())

    environment = task.environment_requirements
    assert environment.docker_image == (
        "docker.io/swebench/swesmith.x86_64.anuken_1776_mindustry.2ad41a90@" + "sha256:" + "0" * 64
    )
    assert environment.working_directory == "/testbed"
    setup = environment.setup_commands[0]
    assert f"if ! git checkout --force --quiet {INSTANCE} 2>/dev/null; then" in setup
    assert f"git fetch --quiet --no-tags origin {INSTANCE}" in setup
    assert "git checkout --force --quiet HEAD~1" in setup
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert task.grader.argv[:3] == (
        "bash",
        "/tests/swesmith_grade.sh",
        "java",
    )
    assert task.grader.argv[3] == "./gradlew test --rerun-tasks --continue --no-daemon --console=plain || true"
    assert task.grader.argv[4] == "300.0"
    assert task.grader.argv[5:] == (
        "/tests",
        "/testbed",
        swesmith_languages.BUG_COMMIT_FILE,
    )
    assert isinstance(task.grader.reward, FileReward)
    assert [reward.path for reward in task.grader.reward.files] == ["/logs/verifier/reward.txt"]


def test_instruction_states_the_bug_report_and_the_released_ids():
    prompt = _convert("java", _row()).context.events[0].content
    assert "Loading a save throws SaveIO$SaveException." in prompt
    assert "ApplicationTests.saveLoad()" in prompt
    assert "ApplicationTests.[1] null" in prompt
    assert "1 further tests must keep passing." in prompt
    assert "upstream fix" in prompt


def test_verifier_reads_the_released_ids_and_the_mutation_patch_from_its_own_resources():
    task = _convert("java", _row())
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert set(resources) == {
        "swesmith_grade.sh",
        "swesmith_normalize.awk",
        "swesmith_junit_records.awk",
        "swesmith_go_records.awk",
        "swesmith_reward.awk",
        "fail_to_pass.ids",
        "pass_to_pass.ids",
        "config.json",
    }
    assert resources["fail_to_pass.ids"] == b"ApplicationTests.saveLoad()\x1eApplicationTests.[1] null\x1e"
    assert json.loads(resources["config.json"]) == {"workdir": "/testbed", "bug_patch": MUTATION_PATCH}
    assert task.labels["issue_text"] == "present"


def test_go_task_without_issue_text_is_still_a_test_driven_task():
    task = _convert("go", _row("go"))
    assert task.grader.argv[3] == "go test -v ./..."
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


def test_golden_control_reverses_the_released_mutation():
    task = _convert("java", _row())
    command = golden_fix(task)
    assert command is not None
    assert "git apply --reverse --verbose /tmp/swesmith-fix.patch ||" in command.command
    assert "-a\n+b" in command.command
    assert command.command.startswith("set -u\ncd /testbed\n")
    script = Path(tempfile.mkdtemp()) / "golden.sh"
    script.write_text(command.command)
    assert subprocess.run(("bash", "-n", str(script)), capture_output=True).returncode == 0


def test_each_receipt_is_pinned_to_the_payload_the_recipe_downloads():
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


def _fixture_repository(tmp_path: Path, *, failure: bool) -> tuple[Path, str]:
    repository = tmp_path / "repo"
    (repository / "core/src/main/java").mkdir(parents=True)
    (repository / "core/src/test/java").mkdir(parents=True)
    (repository / "core/src/main/java/Main.java").write_text("class Main {}\n")
    (repository / "core/src/test/java/ApplicationTests.java").write_text("class ApplicationTests {}\n")
    outcome = '<failure message="broken"/>' if failure else ""
    suite = (
        '<testsuite name="ApplicationTests">'
        f'<testcase name="saveLoad()" classname="ApplicationTests">{outcome}</testcase>'
        "</testsuite>"
    )
    (repository / "gradlew").write_text(
        "#!/bin/bash\n"
        "mkdir -p build/test-results/test\n"
        "if [ -f core/src/test/java/ApplicationTests.java ]; then\n"
        "cat > build/test-results/test/TEST-ApplicationTests.xml <<'XML'\n"
        f"{suite}\n"
        "XML\n"
        "fi\n"
    )
    (repository / "gradlew").chmod(0o755)
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "bug")
    return repository, _git(repository, "rev-parse", "HEAD").strip()


def _grade(tmp_path: Path, repository: Path, bug_commit: str | None) -> str:
    tests = tmp_path / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    for name in (
        "swesmith_normalize.awk",
        "swesmith_junit_records.awk",
        "swesmith_go_records.awk",
        "swesmith_reward.awk",
        "swesmith_grade.sh",
    ):
        (tests / name).write_bytes((swesmith_languages.HERE / name).read_bytes())
    (tests / "fail_to_pass.ids").write_bytes(b"ApplicationTests.saveLoad()\x1e")
    (tests / "pass_to_pass.ids").write_bytes(b"")
    record = tmp_path / "bug-commit"
    if bug_commit is not None:
        record.write_text(bug_commit + "\n")
    logs = tmp_path / "logs"
    subprocess.run(
        (
            "bash",
            str(tests / "swesmith_grade.sh"),
            "java",
            "./gradlew test",
            "60",
            str(tests),
            str(repository),
            str(record),
            str(logs),
        ),
        check=True,
    )
    return (logs / "reward.txt").read_text().strip()


def test_the_verifier_rewards_a_passing_suite_and_zero_for_a_failing_one(tmp_path):
    passing, commit = _fixture_repository(tmp_path, failure=False)
    assert _grade(tmp_path / "pass", passing, commit) == "1"
    failing, failing_commit = _fixture_repository(tmp_path / "fail", failure=True)
    assert _grade(tmp_path / "fail", failing, failing_commit) == "0"


def test_the_verifier_refuses_to_grade_without_the_bug_commit_record(tmp_path):
    repository, _ = _fixture_repository(tmp_path, failure=False)
    assert _grade(tmp_path, repository, None) == "0"
    report = (tmp_path / "logs/control_report.txt").read_text()
    assert "setup did not record the tree to grade" in report


def test_the_verifier_restores_a_deleted_test_file_before_grading(tmp_path):
    repository, commit = _fixture_repository(tmp_path, failure=False)
    (repository / "core/src/test/java/ApplicationTests.java").unlink()
    assert _grade(tmp_path, repository, commit) == "1"
    assert (repository / "core/src/test/java/ApplicationTests.java").exists()
