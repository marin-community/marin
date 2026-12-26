# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import AgentMachine, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import swe_polybench
from experiments.post_training.task_curation.datasets.swe_polybench import (
    convert,
    golden_fix,
    sources,
)

INSTANCE = "sveltejs__svelte-416"
DIGEST = "sha256:" + "0" * 64
TEST_PATCH = (
    "diff --git a/packages/svelte/tests/runtime-runes/suite/a.test.js "
    "b/packages/svelte/tests/runtime-runes/suite/a.test.js\n"
    "--- a/packages/svelte/tests/runtime-runes/suite/a.test.js\n"
    "+++ b/packages/svelte/tests/runtime-runes/suite/a.test.js\n"
    "@@ -1 +1,2 @@\n"
    " existing();\n"
    "+added();\n"
)
GOLD_PATCH = "--- a/src/x.js\n+++ b/src/x.js\n@@ -1 +1 @@\n-a\n+b\n"


def _row(**overrides) -> RawRow:
    data = {
        "instance_id": INSTANCE,
        "repo": "sveltejs/svelte",
        "language": "JavaScript",
        "problem_statement": "`{@render}` ignores a snippet argument.",
        "base_commit": "0adcdc80d5ef3a40086a8abd6e2f55164a7c2597",
        "patch": GOLD_PATCH,
        "test_patch": TEST_PATCH,
        "test_command": ". /usr/local/nvm/nvm.sh && nvm use 16.20.2 && npm run test -- --reporter json --exit",
        "Dockerfile": "From polybench_javascript_base\nWORKDIR /testbed\nCOPY . .\n",
        "F2P": "['generate shared helpers computed-values-function-dependency']",
        "P2P": "['parse binding', 'generate shared helpers if-block-elseif']",
        "task_category": "Bug Fix",
    }
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


@pytest.fixture(autouse=True)
def published_image(monkeypatch):
    monkeypatch.setattr(swe_polybench, "PUBLISHED_IMAGES", {INSTANCE: {"tag": "v1.1", "digest": DIGEST}})


def _convert(row: RawRow | None = None) -> TaskSpec:
    return convert(row or _row(), ConversionContext({}, None))


def test_the_task_runs_in_the_released_image_and_its_own_test_command():
    task = _convert()

    environment = task.environment_requirements
    assert environment.docker_image == f"{swe_polybench.RELEASE_IMAGE.format(instance=INSTANCE)}@{DIGEST}"
    assert environment.working_directory == "/testbed"
    assert environment.setup_commands[0].endswith("git rev-parse HEAD > /tmp/swe-polybench-base-commit")
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert task.grader.argv == ("python3", "/tests/swe_polybench_grade.py", "/tests", "/testbed")
    assert isinstance(task.grader.reward, FileReward)
    assert [reward.path for reward in task.grader.reward.files] == ["/logs/verifier/reward.txt"]
    assert task.tags == ("eval", "agentic", "multi-turn", "swe", "swe-repo", "benchmark", "language:javascript")


def test_the_instruction_carries_the_issue_and_the_released_ids():
    prompt = _convert().context.events[0].content
    assert "`{@render}` ignores a snippet argument." in prompt
    assert "generate shared helpers computed-values-function-dependency" in prompt
    assert "2 further tests must keep passing." in prompt
    assert "upstream fix" in prompt


def test_the_verifier_reads_every_field_it_grades_from_its_own_resources():
    task = _convert()
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert set(resources) == {"swe_polybench_grade.py", "config.json"}
    config = json.loads(resources["config.json"])
    assert config["fail_to_pass"] == ["generate shared helpers computed-values-function-dependency"]
    assert config["pass_to_pass"] == ["parse binding", "generate shared helpers if-block-elseif"]
    assert config["test_patch"] == TEST_PATCH
    assert config["parser"] == "mocha"
    assert config["gold_patch"] == GOLD_PATCH
    assert config["workdir"] == "/testbed"


def test_an_unpublished_image_leaves_the_row_without_an_environment(monkeypatch):
    monkeypatch.setattr(swe_polybench, "PUBLISHED_IMAGES", {})
    rejected = _convert()
    assert isinstance(rejected, ImportRejection) and rejected.reason == "image_not_published"


def test_a_row_the_release_cannot_grade_is_a_source_defect():
    assert _convert(_row(test_command="")).reason == "missing_test_command"
    assert _convert(_row(test_patch="")).reason == "missing_test_patch"
    assert _convert(_row(F2P="[]")).reason == "no_fail_to_pass"
    assert _convert(_row(F2P="not a list")).reason == "malformed_f2p"
    assert _convert(_row(P2P="['a', ' ']")).reason == "malformed_p2p"
    assert _convert(_row(repo="Nobody/Nowhere")).reason == "unlisted_repository"
    oversized = _convert(_row(test_patch="x" * (swe_polybench.PATCH_BUDGET_BYTES + 1)))
    assert oversized.reason == "patch_pair_over_resource_budget"


def test_each_repository_keeps_its_own_test_id_convention():
    assert _convert(_row(repo="mrdoob/three.js", language="JavaScript")).labels["parser"] == "tap"
    assert _convert(_row(repo="prettier/prettier", language="JavaScript")).labels["parser"] == "jest"
    assert _convert(_row(repo="angular/angular", language="TypeScript")).labels["parser"] == "bazel"


def test_the_golden_control_applies_the_released_pull_request_patch():
    command = golden_fix(_convert())
    assert command is not None
    assert command.command.startswith("set -u\ncd /testbed\n")
    assert "git apply --verbose /tmp/polybench-fix.patch" in command.command
    assert "-a\n+b" in command.command
    # A line that starts with a shell operator is a bash syntax error, which fails every control.
    assert not [line for line in command.command.splitlines() if line.strip().startswith(("||", "&&", "|"))]
    subprocess.run(("bash", "-n", "-c", command.command), check=True)


def test_both_sources_declare_an_evaluation_population_with_a_pinned_receipt():
    javascript, typescript = sources()
    assert [javascript.info.id, typescript.info.id] == [
        "AmazonScience:SWE-PolyBench/javascript",
        "AmazonScience:SWE-PolyBench/typescript",
    ]
    for source in (javascript, typescript):
        assert source.intended_use.value == "eval"
        assert "benchmark" in source.info.tags
        receipt = source.info.license_receipt
        assert receipt is not None and receipt.classification is LicenseClass.PERMISSIVE
        assert (receipt.dataset_id, receipt.revision) == (source.config.source.repo, source.config.source.revision)
        assert source.config.source.files == ("test.csv",)
        source.require_license()


def test_each_language_selects_only_its_own_rows():
    javascript, typescript = sources()
    context = ConversionContext({}, None)
    assert javascript.config.source.select({"language": "JavaScript"}, context)
    assert not javascript.config.source.select({"language": "TypeScript"}, context)
    assert typescript.config.source.select({"language": "TypeScript"}, context)
    assert not typescript.config.source.select({"language": "JavaScript"}, context)


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ("git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-C", str(repository), *arguments),
        check=True,
        capture_output=True,
        text=True,
    ).stdout


MOCHA_PASS = json.dumps(
    {
        "stats": {"passes": 2, "failures": 0},
        "passes": [{"fullTitle": "adds a snippet argument"}, {"fullTitle": "keeps parsing"}],
        "failures": [],
    }
)
MOCHA_FAIL = json.dumps(
    {
        "stats": {"passes": 1, "failures": 1},
        "passes": [{"fullTitle": "keeps parsing"}],
        "failures": [{"fullTitle": "adds a snippet argument"}],
    }
)
MOCHA_JEST_FILE = json.dumps(
    {
        "numFailedTestSuites": 0,
        "testResults": [
            {
                "name": "/testbed/tests/a.test.js",
                "assertionResults": [
                    {"fullName": "adds a snippet argument", "title": "adds a snippet argument", "status": "passed"},
                    {"fullName": "keeps parsing", "title": "keeps parsing", "status": "passed"},
                ],
            }
        ],
    }
)
TAP_OUTPUT = "TAP version 13\nok 7 adds a snippet argument\nok 8 keeps parsing\n"


def _fixture_repository(tmp_path: Path, report: str) -> tuple[Path, str]:
    """A repository whose ``run-tests`` prints the report the runner would produce."""
    repository = tmp_path / "repo"
    (repository / "tests").mkdir(parents=True)
    (repository / "tests/a.test.js").write_text("test('old');\n")
    (repository / "run-tests").write_text(f"#!/bin/bash\ncat <<'REPORT'\n{report}\nREPORT\n")
    (repository / "run-tests").chmod(0o755)
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "before")
    return repository, _git(repository, "rev-parse", "HEAD").strip()


TEST_PATCH_FIXTURE = (
    "diff --git a/tests/a.test.js b/tests/a.test.js\n"
    "--- a/tests/a.test.js\n"
    "+++ b/tests/a.test.js\n"
    "@@ -1 +1,2 @@\n"
    " test('old');\n"
    "+test('adds a snippet argument');\n"
)


def _grade(tmp_path: Path, repository: Path, *, base_commit: str, parser: str = "mocha") -> str:
    tests = tmp_path / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    (tests / "swe_polybench_grade.py").write_bytes((swe_polybench.HERE / "swe_polybench_grade.py").read_bytes())
    (tests / "config.json").write_text(
        json.dumps(
            {
                "workdir": str(repository),
                "base_commit": base_commit,
                "base_commit_file": str(tmp_path / "base-commit"),
                "test_patch": TEST_PATCH_FIXTURE,
                "test_command": "./run-tests --reporter json",
                "timeout_seconds": 60,
                "parser": parser,
                "fail_to_pass": ["adds a snippet argument"],
                "pass_to_pass": ["keeps parsing"],
                "gold_patch": "",
            }
        )
    )
    logs = tmp_path / "logs"
    subprocess.run(
        ("python3", str(tests / "swe_polybench_grade.py"), str(tests), str(repository), str(logs)),
        check=True,
    )
    return (logs / "reward.txt").read_text().strip()


def test_the_verifier_rewards_a_passing_report_and_zero_for_a_failing_one(tmp_path):
    passing, commit = _fixture_repository(tmp_path / "pass", MOCHA_PASS)
    assert _grade(tmp_path / "pass", passing, base_commit=commit) == "1"
    failing, failing_commit = _fixture_repository(tmp_path / "fail", MOCHA_FAIL)
    assert _grade(tmp_path / "fail", failing, base_commit=failing_commit) == "0"
    report = (tmp_path / "fail/logs/control_report.txt").read_text()
    assert "F2P\tmissing\tadds a snippet argument" in report


def test_the_verifier_accepts_the_release_id_conventions_of_each_runner(tmp_path):
    jest, jest_commit = _fixture_repository(tmp_path / "jest", MOCHA_JEST_FILE)
    assert _grade(tmp_path / "jest", jest, base_commit=jest_commit, parser="jest") == "1"
    tap, tap_commit = _fixture_repository(tmp_path / "tap", TAP_OUTPUT)
    assert _grade(tmp_path / "tap", tap, base_commit=tap_commit, parser="tap") == "1"


def test_the_verifier_restores_an_edited_test_file_before_it_grades(tmp_path):
    repository, commit = _fixture_repository(tmp_path, MOCHA_PASS)
    (repository / "tests/a.test.js").write_text("test('tampered');\n")
    assert _grade(tmp_path, repository, base_commit=commit) == "1"
    assert (repository / "tests/a.test.js").read_text() == "test('old');\ntest('adds a snippet argument');\n"


def test_the_verifier_refuses_to_grade_without_a_checkout(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _grade(tmp_path, empty, base_commit="deadbeef") == "0"
    assert "no git checkout" in (tmp_path / "logs/control_report.txt").read_text()
