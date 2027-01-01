# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import subprocess
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import AgentMachine, FileReward, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import swe_polybench
from experiments.post_training.task_curation.datasets.swe_polybench import convert, golden_fix, sources

INSTANCE = "sveltejs__svelte-416"
DIGEST = "sha256:" + "0" * 64
RELEASED_TEST = "packages/svelte/tests/runtime-runes/suite/a.test.js"
TEST_PATCH = (
    f"diff --git a/{RELEASED_TEST} b/{RELEASED_TEST}\n"
    f"--- a/{RELEASED_TEST}\n"
    f"+++ b/{RELEASED_TEST}\n"
    "@@ -1 +1,2 @@\n"
    " existing();\n"
    "+added();\n"
)
GOLD_PATCH = "--- a/src/x.js\n+++ b/src/x.js\n@@ -1 +1 @@\n-a\n+b\n"
FAIL_TO_PASS = ["generate shared helpers computed-values-function-dependency"]
PASS_TO_PASS = ["parse binding", "generate shared helpers if-block-elseif"]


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
    monkeypatch.setattr(
        swe_polybench,
        "PUBLISHED_IMAGES",
        {INSTANCE: swe_polybench.PublishedImage(digest=DIGEST, workdir="/testbed")},
    )


def _convert(row: RawRow | None = None) -> TaskSpec:
    return convert(row or _row(), ConversionContext({}, None))


def test_the_task_runs_in_the_released_image_and_its_own_test_command():
    task = _convert()

    environment = task.environment_requirements
    assert environment.docker_image == f"{swe_polybench.RELEASE_IMAGE.format(instance=INSTANCE)}@{DIGEST}"
    assert environment.working_directory == "/testbed"
    subprocess.run(("bash", "-n", "-c", environment.setup_commands[0]), check=True)
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, AgentMachine)
    assert task.grader.argv == ("python3", "/tests/swe_polybench_grade.py", "/tests", "/testbed")
    assert isinstance(task.grader.reward, FileReward)
    assert [reward.path for reward in task.grader.reward.files] == ["/logs/verifier/reward.txt"]
    assert task.tags == ("eval", "agentic", "multi-turn", "swe", "swe-repo", "benchmark", "language:javascript")


def test_the_published_image_workdir_covers_images_built_with_a_different_root(monkeypatch, tmp_path: Path):
    """Some released images put their checkout at /app although the row's Dockerfile says /testbed."""
    monkeypatch.setattr(
        swe_polybench,
        "PUBLISHED_IMAGES",
        {INSTANCE: swe_polybench.PublishedImage(digest=DIGEST, workdir=str(tmp_path))},
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src/x.js").write_text("a\n", encoding="utf-8")
    subprocess.run(("git", "init", "-q"), cwd=tmp_path, check=True)
    task = _convert()

    assert task.environment_requirements.working_directory == str(tmp_path)
    assert task.grader.argv == ("python3", "/tests/swe_polybench_grade.py", "/tests", str(tmp_path))
    command = golden_fix(task)
    assert command is not None
    subprocess.run(("bash", "-lc", command.command), cwd=tmp_path, check=True)
    assert (tmp_path / "src/x.js").read_text(encoding="utf-8") == "b\n"


def test_the_instruction_carries_the_issue_and_the_released_ids():
    prompt = _convert().context.events[0].content
    assert "`{@render}` ignores a snippet argument." in prompt
    assert FAIL_TO_PASS[0] in prompt
    assert "2 further tests must keep passing." in prompt
    assert "upstream fix" in prompt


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
    assert _convert(_row(repo="prettier/prettier", language="JavaScript")).labels["parser"] == "jest"
    assert _convert(_row(repo="angular/angular", language="TypeScript")).labels["parser"] == "bazel"


def test_a_repository_whose_runner_hides_passing_tests_is_a_source_defect():
    """three.js runs QUnit through failonlyreporter, which prints no passing test at all."""
    rejected = _convert(_row(repo="mrdoob/three.js", language="JavaScript"))
    assert isinstance(rejected, ImportRejection) and rejected.reason == "suite_report_hides_passes"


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


def test_the_release_reader_reads_a_patch_past_pythons_csv_field_limit(tmp_path):
    """A released patch quotes its whole diff in one CSV field, well past the standard library's 128 KiB cap."""
    patch = GOLD_PATCH + "+added();\n" * 20_000
    assert len(patch) > 128 * 1024
    quoted = patch.replace(chr(34), chr(34) * 2)
    path = tmp_path / "test.csv"
    path.write_text(
        "instance_id,repo,patch,problem_statement\n"
        f'"{INSTANCE}","sveltejs/svelte","{quoted}","first line\nsecond line"\n',
        encoding="utf-8",
    )

    rows = list(swe_polybench.read_release(StoragePath(str(path)), ConversionContext({}, None)))

    assert rows == [
        {
            "instance_id": INSTANCE,
            "repo": "sveltejs/svelte",
            "patch": patch,
            "problem_statement": "first line\nsecond line",
        }
    ]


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
MOCHA_RELEASED_TITLES = json.dumps(
    {
        "stats": {"passes": 3, "failures": 0},
        "passes": [{"fullTitle": title} for title in (*FAIL_TO_PASS, *PASS_TO_PASS)],
        "failures": [],
    }
)
JEST_PASS = json.dumps(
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
MOCHA_STATUSLESS_TESTS = json.dumps(
    {
        "stats": {"passes": 2, "failures": 0},
        "passes": [{"fullTitle": "adds a snippet argument"}, {"fullTitle": "keeps parsing"}],
        "failures": [],
        "tests": [
            {"title": "adds a snippet argument", "fullTitle": "adds a snippet argument", "duration": 1},
            {"title": "keeps parsing", "fullTitle": "keeps parsing", "duration": 1},
        ],
    }
)
MOCHA_REPOSITORY_REPORTER = json.dumps(
    {
        "stats": {"suites": 1, "tests": 2, "passes": 2, "failures": 0},
        "tests": [
            {
                "title": "adds a snippet argument",
                "fullTitle": "adds a snippet argument",
                "file": "tests/a.test.js",
                "status": "passed",
                "duration": 1,
            },
            {
                "title": "keeps parsing",
                "fullTitle": "keeps parsing",
                "file": "tests/a.test.js",
                "status": "passed",
                "duration": 1,
            },
        ],
    }
)

FIXTURE_PATCH = (
    "diff --git a/tests/a.test.js b/tests/a.test.js\n"
    "--- a/tests/a.test.js\n"
    "+++ b/tests/a.test.js\n"
    "@@ -1 +1,2 @@\n"
    " test('old');\n"
    "+test('adds a snippet argument');\n"
)


def _fixture_repository(root: Path, report: str, files: dict[str, str] | None = None) -> tuple[Path, str]:
    """A repository whose ``run-tests`` prints the report a runner would produce."""
    repository = root / "repo"
    for path, content in (files or {"tests/a.test.js": "test('old');\n"}).items():
        target = repository / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    (repository / "run-tests").write_text(f"#!/bin/bash\ncat <<'REPORT'\n{report}\nREPORT\n")
    (repository / "run-tests").chmod(0o755)
    _git(repository, "init", "--quiet")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "before")
    return repository, _git(repository, "rev-parse", "HEAD").strip()


def _config(
    repository: Path, base_commit: str, root: Path, *, parser: str = "mocha", test_command: str = "./run-tests"
) -> dict:
    return {
        "workdir": str(repository),
        "base_commit": base_commit,
        "base_commit_file": str(root / "base-commit"),
        "test_patch": FIXTURE_PATCH,
        "test_command": test_command,
        "timeout_seconds": 60,
        "parser": parser,
        "fail_to_pass": ["adds a snippet argument"],
        "pass_to_pass": ["keeps parsing"],
        "gold_patch": "",
    }


def _run_grade(
    root: Path, repository: Path, config: dict, resources: dict[str, bytes] | None = None
) -> subprocess.CompletedProcess:
    tests = root / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    payload = resources or {"swe_polybench_grade.py": (swe_polybench.HERE / "swe_polybench_grade.py").read_bytes()}
    for path, content in payload.items():
        (tests / path).write_bytes(content)
    (tests / "config.json").write_text(json.dumps(config))
    return subprocess.run(
        ("python3", str(tests / "swe_polybench_grade.py"), str(tests), str(repository), str(root / "logs")),
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _grade(root: Path, repository: Path, config: dict) -> str:
    _run_grade(root, repository, config)
    return (root / "logs/reward.txt").read_text().strip()


def test_the_verifier_rewards_a_passing_report_and_zero_for_a_failing_one(tmp_path):
    passing, commit = _fixture_repository(tmp_path / "pass", MOCHA_PASS)
    assert _grade(tmp_path / "pass", passing, _config(passing, commit, tmp_path / "pass")) == "1"

    failing, failing_commit = _fixture_repository(tmp_path / "fail", MOCHA_FAIL)
    assert _grade(tmp_path / "fail", failing, _config(failing, failing_commit, tmp_path / "fail")) == "0"
    report = (tmp_path / "fail/logs/control_report.txt").read_text()
    assert "F2P\tmissing\tadds a snippet argument" in report


def test_the_verifier_reads_the_id_convention_of_each_released_runner(tmp_path):
    jest, jest_commit = _fixture_repository(tmp_path / "jest", JEST_PASS)
    assert _grade(tmp_path / "jest", jest, _config(jest, jest_commit, tmp_path / "jest", parser="jest")) == "1"
    tap, tap_commit = _fixture_repository(tmp_path / "tap", TAP_OUTPUT)
    assert _grade(tmp_path / "tap", tap, _config(tap, tap_commit, tmp_path / "tap", parser="tap")) == "1"


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(MOCHA_STATUSLESS_TESTS, id="statusless-tests"),
        pytest.param(MOCHA_REPOSITORY_REPORTER, id="status-per-test"),
        pytest.param(json.dumps(json.loads(MOCHA_PASS), indent=2), id="indented"),
    ],
)
def test_the_verifier_reads_each_mocha_report_shape_its_runners_emit(tmp_path, report):
    """Mocha's own reporter splits status into two arrays; a repository's reporter may indent, or
    carry the status on each test instead, and none of those shapes may hide a passing suite."""
    repository, commit = _fixture_repository(tmp_path, report)
    assert _grade(tmp_path, repository, _config(repository, commit, tmp_path)) == "1"


def test_the_verifier_restores_an_edited_test_file_before_it_grades(tmp_path):
    repository, commit = _fixture_repository(tmp_path, MOCHA_PASS)
    (repository / "tests/a.test.js").write_text("test('tampered');\n")
    assert _grade(tmp_path, repository, _config(repository, commit, tmp_path)) == "1"
    assert (repository / "tests/a.test.js").read_text() == "test('old');\ntest('adds a snippet argument');\n"


def test_the_verifier_refuses_to_grade_without_a_checkout(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _grade(tmp_path, empty, _config(empty, "deadbeef", tmp_path)) == "0"
    assert "no git checkout" in (tmp_path / "logs/control_report.txt").read_text()


def test_the_shipped_verifier_and_its_configuration_grade_the_task_they_belong_to(tmp_path):
    """Drive the task's own shipped resources, so a mis-keyed configuration cannot pass unnoticed."""
    released = {RELEASED_TEST: "existing();\n"}
    repository, commit = _fixture_repository(tmp_path, MOCHA_RELEASED_TITLES, released)
    resources = {resource.path: resource_bytes(resource) for resource in _convert().resources.verifier}
    config = json.loads(resources["config.json"])
    config.update(
        {
            "workdir": str(repository),
            "base_commit": commit,
            "base_commit_file": str(tmp_path / "base-commit"),
            "test_command": "./run-tests",
            "test_patch": TEST_PATCH,
            "gold_patch": "",
        }
    )
    _run_grade(tmp_path, repository, config, resources)
    logs = tmp_path / "logs"
    assert (logs / "reward.txt").read_text().strip() == "1"
    assert FAIL_TO_PASS[0] in (logs / "test_output.txt").read_text()


def test_the_verifier_grades_an_image_that_ships_no_git_checkout(tmp_path):
    """Some released images carry the repository without its Git directory."""
    repository, commit = _fixture_repository(tmp_path, MOCHA_PASS)
    subprocess.run(("rm", "-rf", str(repository / ".git")), check=True)
    assert _grade(tmp_path, repository, _config(repository, commit, tmp_path)) == "1"


def test_the_verifier_prints_why_a_control_failed(tmp_path):
    """A failed control must explain itself in the job's output, which is all the operator sees."""
    repository, commit = _fixture_repository(tmp_path, MOCHA_FAIL)
    completed = _run_grade(tmp_path, repository, _config(repository, commit, tmp_path))
    assert "F2P\tmissing\tadds a snippet argument" in completed.stdout
    assert "--- suite output head ---" in completed.stdout


def test_the_verifier_drains_a_suite_that_prints_past_the_pipe_buffer(tmp_path):
    """Jest and Mocha print more than a pipe buffer, which strands a reader that waits for exit first."""

    chatty = "yes 'a diagnostic line the runner prints' | head -n 4000 && ./run-tests"
    repository, commit = _fixture_repository(tmp_path, MOCHA_PASS)
    assert _grade(tmp_path, repository, _config(repository, commit, tmp_path, test_command=chatty)) == "1"


def test_the_verifier_stays_within_the_interpreter_its_images_ship():
    """Images older than Python 3.6 read the verifier as a syntax error, so it cannot use f-strings."""
    tree = ast.parse((swe_polybench.HERE / "swe_polybench_grade.py").read_text())

    assert [node.lineno for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)] == []
