# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""pytest_arm writes result.json for a unit-test arm (r2253: bare pytest passed 18 tests but wrote none)."""

import json
from pathlib import Path

from experiments.belay_loop import pytest_arm


def test_counts_from_r2253s_summary_line():
    # The last lines of r2253's stdout.log (known good: exit 0, all passed).
    out = ".................. [100%]\n18 passed in 14.19s\n"
    assert pytest_arm.parse_counts(out) == {"passed": 18, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0,
                                            "xpassed": 0}  # fmt: skip
    assert pytest_arm.result(0, pytest_arm.parse_counts(out), 14.2, [])["metrics"]["tests_ok"] == 1.0


def test_failures_and_errors_are_not_ok():
    counts = pytest_arm.parse_counts("FAILED a.py::t - assert 1 == 2\n3 failed, 15 passed, 1 error in 2.0s\n")
    assert (counts["failed"], counts["passed"], counts["errors"]) == (3, 15, 1)
    assert pytest_arm.result(1, counts, 2.0, [])["metrics"]["tests_ok"] == 0.0
    assert pytest_arm.result(5, pytest_arm.parse_counts("no tests ran in 0.01s\n"), 0.0, [])["metrics"]["tests_ok"] == 0.0


def test_end_to_end_writes_result_json(tmp_path, monkeypatch):
    run = tmp_path / "run"
    monkeypatch.setenv("LOOP_RUN_DIR", str(run))
    tests = tmp_path / "t"
    tests.mkdir()
    (tests / "test_tiny.py").write_text("def test_a():\n    assert True\n\ndef test_b():\n    assert 1 == 2\n")
    code = pytest_arm.main([str(tests / "test_tiny.py"), "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                            "--rootdir", str(tests)])  # fmt: skip
    assert code == 1
    res = json.loads((run / "result.json").read_text())
    assert res["metrics"]["passed"] == 1 and res["metrics"]["failed"] == 1 and res["metrics"]["tests_ok"] == 0.0
    assert (run / "pytest.txt").exists()


def test_arm_sh_routes_bare_pytest_to_the_wrapper():
    text = (Path(__file__).parent / "arm.sh").read_text()
    assert 'if [ "${ARM_MODULE:-}" = "pytest" ]; then ARM_MODULE=experiments.belay_loop.pytest_arm; fi' in text
    assert text.index("ARM_MODULE=experiments.belay_loop.pytest_arm") < text.index('exec "$VENV/bin/python" -m')
