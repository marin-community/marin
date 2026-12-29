# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from verifyit.grade import Status, run
from verifyit.modes import grade_junit
from verifyit.spec import JunitSpec
from verifyit.spec import TestIdMatching as Matching

MAVEN_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="com.example.CalcTest" tests="4" failures="1" errors="1" skipped="1">
  <testcase classname="com.example.CalcTest" name="addsTwo" time="0.01"/>
  <testcase classname="com.example.CalcTest" name="addsNegatives" time="0.01">
    <failure message="expected:&lt;-5&gt; but was:&lt;5&gt;" type="java.lang.AssertionError"/>
  </testcase>
  <testcase classname="com.example.CalcTest" name="dividesByZero" time="0.01">
    <error message="boom" type="java.lang.RuntimeException"/>
  </testcase>
  <testcase classname="com.example.CalcTest" name="pending" time="0.0">
    <skipped/>
  </testcase>
</testsuite>
"""

CLEAN_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="com.example.CalcTest" tests="1" failures="0">
  <testcase classname="com.example.CalcTest" name="addsTwo" time="0.01"/>
</testsuite>
"""

ADDS_TWO = "com.example.CalcTest.addsTwo"
ADDS_NEGATIVES = "com.example.CalcTest.addsNegatives"


def _workspace(tmp_path: Path, report: str, name: str = "target/surefire-reports/TEST-com.example.CalcTest.xml") -> Path:
    workspace = tmp_path / "workspace"
    path = workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report)
    (workspace / "report-input.json").write_text(json.dumps({name: report}))
    (workspace / "reporter.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "for name,content in json.loads(Path('report-input.json').read_text()).items():\n"
        " p=Path(name);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)\n"
    )
    return workspace


def test_junit_required_ids_pass_scores_one(tmp_path):
    workspace = _workspace(tmp_path, MAVEN_REPORT)
    spec = JunitSpec(command="python3 reporter.py", must_pass=(ADDS_TWO,))
    reward = grade_junit.grade(spec, tmp_path, workspace)
    assert reward.reward == 1.0
    assert reward.detail["passed"] == 1


def test_junit_failure_element_fails_the_required_id(tmp_path):
    workspace = _workspace(tmp_path, MAVEN_REPORT)
    spec = JunitSpec(command="python3 reporter.py", must_pass=(ADDS_TWO,), must_not_break=(ADDS_NEGATIVES,))
    reward = grade_junit.grade(spec, tmp_path, workspace)
    assert reward.reward == 0.0
    assert reward.detail["first_failure"] == ADDS_NEGATIVES


def test_junit_missing_required_id_fails(tmp_path):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    missing = "com.example.CalcTest.neverRan"
    reward = grade_junit.grade(JunitSpec(command="python3 reporter.py", must_pass=(missing,)), tmp_path, workspace)
    assert reward.reward == 0.0
    assert reward.detail["first_failure"] == missing


def test_junit_without_id_lists_requires_every_case_to_pass(tmp_path):
    assert (
        grade_junit.grade(JunitSpec(command="python3 reporter.py"), tmp_path, _workspace(tmp_path, MAVEN_REPORT)).reward
        == 0.0
    )
    assert (
        grade_junit.grade(JunitSpec(command="python3 reporter.py"), tmp_path, _workspace(tmp_path, CLEAN_REPORT)).reward
        == 1.0
    )


def test_junit_skipped_case_is_neither_passed_nor_failed(tmp_path):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    (workspace / "target/surefire-reports/TEST-com.example.SkipTest.xml").write_text(
        '<testsuite name="s"><testcase classname="com.example.SkipTest" name="pending"><skipped/></testcase></testsuite>'
    )
    inputs = json.loads((workspace / "report-input.json").read_text())
    inputs["target/surefire-reports/TEST-com.example.SkipTest.xml"] = (
        workspace / "target/surefire-reports/TEST-com.example.SkipTest.xml"
    ).read_text()
    (workspace / "report-input.json").write_text(json.dumps(inputs))
    reward = grade_junit.grade(JunitSpec(command="python3 reporter.py"), tmp_path, workspace)
    assert (reward.reward, reward.detail["total"]) == (1.0, 1)


def test_junit_no_report_files_scores_zero_with_reason(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    reward = grade_junit.grade(JunitSpec(command="true"), tmp_path, workspace)
    assert reward.reward == 0.0
    assert reward.detail["reason"] == "no_report"


def test_junit_restored_report_replaces_the_workspace_copy(tmp_path):
    workspace = _workspace(tmp_path, MAVEN_REPORT, name="results.xml")
    tests_dir = tmp_path / "tests_dir"
    tests_dir.mkdir()
    (tests_dir / "input.xml").write_text(CLEAN_REPORT)
    (workspace / "input.xml").write_text(MAVEN_REPORT)
    spec = JunitSpec(command="cp input.xml results.xml", report="results.xml", restore=("input.xml",))
    assert grade_junit.grade(spec, tests_dir, workspace).reward == 1.0


def test_junit_command_timeout_scores_zero_with_reason(tmp_path):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    reward = grade_junit.grade(JunitSpec(command="sleep 30", timeout=0.5), tmp_path, workspace)
    assert reward.reward == 0.0
    assert reward.detail["reason"] == "timeout"


def test_junit_duplicate_failure_cannot_be_overwritten_by_later_pass(tmp_path):
    workspace = _workspace(
        tmp_path,
        '<testsuite><testcase classname="Suite" name="same"><failure/></testcase>'
        '<testcase classname="Suite" name="same"/></testsuite>',
        name="a.xml",
    )
    (workspace / "b.xml").write_text(
        '<testsuite><testcase classname="Suite" name="same"/>' '<testcase classname="Other" name="same"/></testsuite>'
    )
    inputs = json.loads((workspace / "report-input.json").read_text())
    inputs["b.xml"] = (workspace / "b.xml").read_text()
    (workspace / "report-input.json").write_text(json.dumps(inputs))
    protected = JunitSpec(command="python3 reporter.py", report="*.xml", must_not_break=("Suite.same",))
    reward = grade_junit.grade(protected, tmp_path, workspace)
    assert (reward.reward, reward.detail["first_failure"]) == (0.0, "Suite.same")
    distinct = JunitSpec(command="python3 reporter.py", report="*.xml", must_pass=("Other.same",))
    assert grade_junit.grade(distinct, tmp_path, workspace).reward == 1.0


@pytest.mark.parametrize("command", ["true", "false"])
def test_junit_failclosed_does_not_reuse_stale_passing_report(tmp_path, command):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text(f'mode="junit"\ncommand="{command}"\nmust_pass=["{ADDS_TWO}"]\n')
    reward = run(tests / "verifier.toml", workspace)
    assert reward.reward == 0
    assert reward.detail["reason"] == "no_report"


@pytest.mark.parametrize("exit_code", [1, 2])
def test_junit_failclosed_producer_error_after_fresh_passing_report_is_unscored(tmp_path, exit_code):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    (workspace / "failed-runner.sh").write_text(f"python3 reporter.py\nexit {exit_code}\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text(f'mode="junit"\ncommand="bash failed-runner.sh"\nmust_pass=["{ADDS_TWO}"]\n')
    reward = run(tests / "verifier.toml", workspace)
    assert reward.status == Status.INFRA_ERROR
    assert reward.reward == 0


def test_junit_report_cleanup_rejects_external_symlink_before_deleting_any_output(tmp_path):
    workspace = _workspace(tmp_path, CLEAN_REPORT, name="a.xml")
    outside = tmp_path / "outside.xml"
    outside.write_text(CLEAN_REPORT)
    (workspace / "b.xml").symlink_to(outside)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text('mode="junit"\ncommand="true"\nreport="*.xml"\n')
    reward = run(tests / "verifier.toml", workspace)
    assert reward.status == Status.INVALID_TASK
    assert (workspace / "a.xml").read_text() == CLEAN_REPORT
    assert outside.read_text() == CLEAN_REPORT


@pytest.mark.parametrize(
    "attributes", ['tests="2" failures="1"', 'tests="1" failures="1"', 'tests="1" errors="1"', 'tests="1" skipped="1"']
)
def test_junit_failclosed_declared_counts_cannot_hide_missing_or_failed_cases(tmp_path, attributes):
    workspace = _workspace(tmp_path, f'<testsuite {attributes}><testcase classname="Suite" name="Pass"/></testsuite>')
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text('mode="junit"\ncommand="python3 reporter.py"\nmust_pass=["Suite.Pass"]\n')
    reward = run(tests / "verifier.toml", workspace)
    assert reward.status == Status.INFRA_ERROR
    assert reward.reward == 0


def test_junit_nested_suite_counts_validate_without_double_counting_skipped_cases(tmp_path):
    report = (
        '<testsuites tests="2" failures="0" errors="0" skipped="1">'
        '<testsuite tests="2" failures="0" errors="0" skipped="1">'
        '<testcase classname="Suite" name="Pass"/>'
        '<testcase classname="Suite" name="Skip"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )
    workspace = _workspace(tmp_path, report)
    reward = grade_junit.grade(JunitSpec(command="python3 reporter.py", must_pass=("Suite.Pass",)), tmp_path, workspace)
    assert reward.reward == 1


GRADLE_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="ApplicationTests" tests="2" failures="0">
  <testcase classname="ApplicationTests" name="saveLoad()" time="0.1"/>
  <testcase classname="ApplicationTests" name="[1] null" time="0.1"/>
</testsuite>
"""


def test_junit_name_only_matches_a_released_id_without_the_class_or_parameter_list(tmp_path):
    workspace = _workspace(tmp_path, GRADLE_REPORT, name="build/test-results/test/TEST-ApplicationTests.xml")
    spec = JunitSpec(command="python3 reporter.py", must_pass=("saveLoad",), id_matching=Matching.NAME_ONLY)
    assert grade_junit.grade(spec, tmp_path, workspace).reward == 1.0


def test_junit_name_only_requires_every_class_that_reports_the_name(tmp_path):
    report = (
        '<testsuite><testcase classname="a.CalcTest" name="addsTwo"/>'
        '<testcase classname="b.CalcTest" name="addsTwo"><failure/></testcase></testsuite>'
    )
    workspace = _workspace(tmp_path, report, name="results.xml")
    spec = JunitSpec(
        command="python3 reporter.py", report="results.xml", must_pass=("addsTwo",), id_matching=Matching.NAME_ONLY
    )
    reward = grade_junit.grade(spec, tmp_path, workspace)
    assert (reward.reward, reward.detail["first_failure"]) == (0.0, "addsTwo")


def test_junit_name_only_keeps_a_prefixed_id_strict(tmp_path):
    report = '<testsuite><testcase classname="a.CalcTest" name="addsTwo"/></testsuite>'
    workspace = _workspace(tmp_path, report, name="results.xml")
    spec = JunitSpec(
        command="python3 reporter.py",
        report="results.xml",
        must_pass=("b.CalcTest.addsTwo",),
        id_matching=Matching.NAME_ONLY,
    )
    reward = grade_junit.grade(spec, tmp_path, workspace)
    assert (reward.reward, reward.detail["first_failure"]) == (0.0, "b.CalcTest.addsTwo")


def test_junit_name_only_ignores_a_trailing_parameter_list_on_either_side(tmp_path):
    workspace = _workspace(tmp_path, CLEAN_REPORT)
    spec = JunitSpec(command="python3 reporter.py", must_pass=(ADDS_TWO + "()",), id_matching=Matching.NAME_ONLY)
    assert grade_junit.grade(spec, tmp_path, workspace).reward == 1.0


def test_junit_name_only_round_trips_through_a_verifier_spec(tmp_path):
    workspace = _workspace(tmp_path, GRADLE_REPORT, name="build/test-results/test/TEST-ApplicationTests.xml")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text(
        'mode="junit"\ncommand="python3 reporter.py"\nmust_pass=["saveLoad"]\nid_matching="name_only"\n'
    )
    assert run(tests / "verifier.toml", workspace).reward == 1


def test_junit_refuses_an_id_matching_only_another_mode_implements(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verifier.toml").write_text('mode="junit"\ncommand="true"\nid_matching="unique_prefix"\n')
    assert run(tests / "verifier.toml", _workspace(tmp_path, CLEAN_REPORT)).status == Status.INVALID_TASK
