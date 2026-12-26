#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one SWE-PolyBench row inside its released image.

The task starts on the repository the release built its image from. The verifier restores every test
file the released test patch touches to that commit, applies the test patch, runs the row's own test
command and reads the runner's structured report. A row is resolved when every released fail-to-pass
id was reported as passing and no released pass-to-pass id was reported as failing.

The release assigns a different test runner and therefore a different id convention to each
repository: Mocha's ``fullTitle``, Jest's ``file->fullName`` or ``file->title``, TAP's numbered
``ok`` lines, and Bazel's per-target summary lines. Every test the report establishes is recorded with
all the spellings the release uses for that runner, so a row's ids match whichever convention the
release recorded them in.

Usage: ``swe_polybench_grade.py TESTS_DIR WORKDIR [LOG_DIR]`` with ``config.json`` beside this script.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

TESTBED = "/testbed"
DEFAULT_LOG_DIR = "/logs/verifier"
TEST_PATCH_FILE = "/tmp/swe-polybench-test.patch"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return ANSI.sub("", text)


def json_objects(text: str, anchor: str) -> list[dict]:
    """Every JSON object ``text`` holds that starts at ``anchor``, in order of appearance."""
    decoder = json.JSONDecoder()
    found: list[dict] = []
    start = 0
    while (index := text.find(anchor, start)) != -1:
        try:
            payload, end = decoder.raw_decode(text, index)
        except ValueError:
            start = index + 1
            continue
        if isinstance(payload, dict):
            found.append(payload)
        start = end
    return found


def path_aliases(path: str) -> set[str]:
    """The spellings a report and a released id may use for the same file."""
    aliases = {path}
    if path.startswith(TESTBED + "/"):
        aliases.add(path[len(TESTBED) + 1 :])
    elif path and not path.startswith("/"):
        aliases.add(f"{TESTBED}/{path}")
    return aliases


def add(records: dict[str, set[str]], name: str, status: str) -> None:
    if name:
        records.setdefault(name, set()).add(status)


def record_title(records: dict[str, set[str]], file_name: str, title: str, status: str, separator: str) -> None:
    """Record one reported test under every file spelling, both joined and bare."""
    if title:
        for file_alias in path_aliases(file_name) if file_name else {""}:
            if file_alias:
                add(records, f"{file_alias}{separator}{title}", status)
            add(records, title, status)


def jest_records(text: str) -> tuple[dict[str, set[str]], bool]:
    """Jest's JSON report: ``testResults[].name`` plus each assertion's ``fullName`` and ``title``."""
    records: dict[str, set[str]] = {}
    for payload in json_objects(text, '{"numFailedTestSuites"'):
        suites = payload.get("testResults")
        if not isinstance(suites, list):
            continue
        for suite in suites:
            if not isinstance(suite, dict):
                continue
            file_name = str(suite.get("name") or "")
            for assertion in suite.get("assertionResults") or ():
                if not isinstance(assertion, dict):
                    continue
                status = str(assertion.get("status") or "")
                if status not in {"passed", "failed"}:
                    continue
                for title in (assertion.get("fullName"), assertion.get("title")):
                    record_title(records, file_name, str(title or ""), status, "->")
        return records, True
    return records, False


def mocha_records(text: str) -> tuple[dict[str, set[str]], bool]:
    """Mocha's JSON report: ``passes``/``failures``, or ``tests``, with a ``fullTitle`` and usually a ``file``."""
    records: dict[str, set[str]] = {}
    for payload in json_objects(text, '{"stats"'):
        if not isinstance(payload.get("passes"), list) or not isinstance(payload.get("failures"), list):
            continue
        reported = [(test, "passed") for test in payload["passes"]] + [(test, "failed") for test in payload["failures"]]
        tests = payload.get("tests")
        if isinstance(tests, list) and tests:
            reported = [
                (test, str(test.get("status") or ""))
                for test in tests
                if isinstance(test, dict) and test.get("status") in {"passed", "failed"}
            ]
        for test, status in reported:
            if not isinstance(test, dict):
                continue
            title = str(test.get("fullTitle") or "")
            file_name = str(test.get("file") or "")
            record_title(records, file_name, title, status, "->")
            if file_name and title:
                for alias in path_aliases(file_name):
                    add(records, f"{alias} {title}", status)
        return records, True
    return records, False


TAP_RE = re.compile(r"^(not ok|ok)\s+(\d+)\s*(?:-\s*)?(.*?)(?:\s+#.*)?$")


def tap_records(text: str) -> tuple[dict[str, set[str]], bool]:
    """TAP output: ``ok <n> <name>``, which the release records with the plan number included."""
    records: dict[str, set[str]] = {}
    found = False
    for line in strip_ansi(text).splitlines():
        match = TAP_RE.match(line.strip())
        if match is None:
            continue
        found = True
        status = "passed" if match.group(1) == "ok" else "failed"
        number, name = match.group(2), match.group(3).strip()
        if name:
            add(records, f"{number} {name}", status)
            add(records, name, status)
    return records, found


BAZEL_PATTERNS = (
    re.compile(r"^(//\S+)\s+(PASSED|FAILED|NO STATUS|TIMEOUT)\b", re.MULTILINE),
    re.compile(r"^(\S+)\s+\.\.\.\s+(PASSED|FAILED)\b", re.MULTILINE),
)


def bazel_records(text: str) -> tuple[dict[str, set[str]], bool]:
    """Bazel's summary names a target ``//path:target``, which the release records as ``/path:target``."""
    records: dict[str, set[str]] = {}
    found = False
    cleaned = strip_ansi(text)
    for pattern in BAZEL_PATTERNS:
        for match in pattern.finditer(cleaned):
            target, verdict = match.group(1), match.group(2)
            if verdict in {"NO STATUS", "TIMEOUT"}:
                continue
            found = True
            status = "passed" if verdict == "PASSED" else "failed"
            add(records, target, status)
            add(records, target[1:] if target.startswith("//") else target, status)
    return records, found


PARSERS = {"jest": jest_records, "mocha": mocha_records, "tap": tap_records, "bazel": bazel_records}


def observed_records(text: str, preferred: str) -> dict[str, set[str]]:
    """Read the row's runner report, trying the repository's own runner before any other.

    A row's repository fixes its runner, so the first parser that finds a report is the one that
    graded the run. The others exist because a repository's runner can also emit another runner's
    report, such as Mocha's TAP output, when the test command selects it.
    """
    for name in (preferred, *(candidate for candidate in PARSERS if candidate != preferred)):
        records, found = PARSERS[name](text)
        if found:
            return records
    return {}


def write_reward(log_dir: Path, reward: int, report_lines: list[str]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "control_report.txt").write_text(
        "\n".join(report_lines) + ("\n" if report_lines else ""), encoding="utf-8"
    )


def test_patch_paths(patch: str) -> list[str]:
    """The paths a unified diff rewrites, from its ``diff --git a/... b/...`` headers."""
    paths: list[str] = []
    for line in patch.splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line.partition("diff --git ")[2].split()
        if len(parts) != 2:
            continue
        candidate = parts[1][2:] if parts[1].startswith("b/") else parts[1]
        if candidate and candidate not in paths:
            paths.append(candidate)
    return paths


def run(command: list[str], *, cwd: str | None = None, stdin: str | None = None, timeout: float | None = None) -> int:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            input=None if stdin is None else stdin.encode(),
            capture_output=True,
            timeout=timeout,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return 127
    return completed.returncode


def restore_test_files(workdir: str, commit: str, paths: list[str], report: list[str]) -> None:
    """Put every path the test patch rewrites back to the tree the task started on."""
    for path in paths:
        if run(["git", "-C", workdir, "cat-file", "-e", f"{commit}:{path}"]) == 0:
            if run(["git", "-C", workdir, "checkout", "--force", commit, "--", path]) != 0:
                report.append(f"could not restore {path} from {commit}")
            continue
        absolute = Path(workdir, path)
        if absolute.exists():
            absolute.unlink()
            report.append(f"removed the untracked test file {path}")


def apply_patch(workdir: str, patch: str, report: list[str]) -> bool:
    if not patch.strip():
        report.append("the released test patch is empty")
        return False
    Path(TEST_PATCH_FILE).write_text(patch, encoding="utf-8")
    if run(["git", "-C", workdir, "apply", "--whitespace=nowarn", "-"], stdin=patch) == 0:
        return True
    if run(["git", "-C", workdir, "apply", "--3way", "--whitespace=nowarn", "-"], stdin=patch) == 0:
        return True
    if run(["patch", "-p1", "--batch", "--fuzz=5", "-i", TEST_PATCH_FILE], cwd=workdir) == 0:
        return True
    report.append("the released test patch does not apply to the started tree")
    return False


def run_suite(workdir: str, command: str, timeout_seconds: float) -> str:
    """Run the row's own test command, bounded, and return its combined output."""
    shell = ["bash", "-c", command]
    if run(["/bin/sh", "-c", "command -v timeout >/dev/null 2>&1"]) == 0:
        completed = subprocess.run(
            ["timeout", "--kill-after=30", str(int(timeout_seconds)), *shell],
            cwd=workdir,
            capture_output=True,
        )
        return completed.stdout.decode(errors="replace") + completed.stderr.decode(errors="replace")
    try:
        completed = subprocess.run(shell, cwd=workdir, capture_output=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as expired:
        return (expired.stdout or b"").decode(errors="replace") + (expired.stderr or b"").decode(errors="replace")
    return completed.stdout.decode(errors="replace") + completed.stderr.decode(errors="replace")


def main() -> int:
    tests_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tests")
    workdir = sys.argv[2] if len(sys.argv) > 2 else TESTBED
    log_dir = Path(sys.argv[3] if len(sys.argv) > 3 else DEFAULT_LOG_DIR)
    config = json.loads((tests_dir / "config.json").read_text(encoding="utf-8"))
    fail_to_pass = [str(value) for value in config["fail_to_pass"]]
    pass_to_pass = [str(value) for value in config["pass_to_pass"]]
    report: list[str] = []

    if not Path(workdir, ".git").exists():
        write_reward(log_dir, 0, [f"no git checkout at {workdir}"])
        return 0

    record = Path(config["base_commit_file"])
    starting_commit = record.read_text().strip() if record.exists() else str(config["base_commit"])
    test_patch = str(config["test_patch"])
    restore_test_files(workdir, starting_commit, test_patch_paths(test_patch), report)
    if not apply_patch(workdir, test_patch, report):
        write_reward(log_dir, 0, [*report, "the hidden tests could not be applied, so the row is unresolved"])
        return 0

    output = run_suite(workdir, str(config["test_command"]), float(config.get("timeout_seconds") or 1200))
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "test_output.txt").write_text(output, encoding="utf-8")

    observed = observed_records(output, str(config.get("parser") or "mocha"))
    passed = {name for name, statuses in observed.items() if "passed" in statuses and "failed" not in statuses}
    failed = {name for name, statuses in observed.items() if "failed" in statuses}
    missing = [name for name in fail_to_pass if name not in passed]
    broken = [name for name in pass_to_pass if name in failed]
    report.extend(f"F2P\tmissing\t{name}" for name in missing)
    report.extend(f"P2P\tfailed\t{name}" for name in broken)
    write_reward(log_dir, 1 if fail_to_pass and not missing and not broken else 0, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
