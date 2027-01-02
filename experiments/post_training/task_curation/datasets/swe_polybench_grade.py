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
``ok`` lines, and Bazel's per-target summary lines. Each reported test is recorded under every spelling
the release uses for that runner, so a row's ids match whichever convention it recorded them in.

The released images span a decade of base images, so this script runs on Python 3.4 and later and
treats a missing Git checkout as an image that only supports patching by ``patch``. It prints its
report, and the head of the suite output when it fails, so a control failure explains itself.

Usage: ``swe_polybench_grade.py TESTS_DIR WORKDIR [LOG_DIR]`` with ``config.json`` beside this script.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile

TESTBED = "/testbed"
DEFAULT_LOG_DIR = "/logs/verifier"
TEST_PATCH_FILE = os.path.join(tempfile.gettempdir(), "swe-polybench-test.{pid}.patch".format(pid=os.getpid()))
"""Unique per grader process, so two graders sharing a sandbox cannot race."""
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TAP = re.compile(r"^(not ok|ok)\s+(\d+)\s*(?:-\s*)?(.*?)(?:\s+#.*)?$")
BAZEL_STATUS = re.compile(r"^(//\S+)\s+(PASSED|FAILED|NO STATUS|TIMEOUT)\b", re.MULTILINE)
BAZEL_SUMMARY = re.compile(r"^(\S+)\s+\.\.\.\s+(PASSED|FAILED)\b", re.MULTILINE)
OUTPUT_HEAD_LINES = 40
OUTPUT_HEAD_CHARS = 6000
TEST_STATUSES = frozenset({"passed", "failed"})


def strip_ansi(text):
    return ANSI.sub("", text)


def json_object_around(text, anchor):
    """The first complete JSON object whose text carries ``anchor``, or ``None``.

    ``anchor`` is a key such as ``"stats"``; the object holding it may open on an earlier line,
    because Mocha's reporter pretty-prints its report. Scans for the matching closing brace outside
    strings so an older interpreter's ``raw_decode`` signature is not required.
    """
    found = text.find(anchor)
    while found != -1:
        start = text.rfind("{", 0, found + 1)
        if start == -1:
            return None
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            character = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character in "{[":
                depth += 1
            elif character in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : index + 1])
                    except ValueError:
                        break
        found = text.find(anchor, found + 1)
    return None


def path_aliases(path, workdir=TESTBED):
    """The spellings a report and a released id may use for the same file.

    Released ids spell paths relative to ``/testbed``, while some published images carry the
    checkout at a different work directory such as ``/app``; every spelling maps to the same file.
    """
    aliases = {path}
    roots = {TESTBED, "/app"}
    if workdir:
        roots.add(workdir.rstrip("/") or "/")
    for root in roots:
        if root == "/":
            continue
        if path.startswith(root + "/"):
            relative = path[len(root) + 1 :]
            aliases.add(relative)
            for alias_root in roots:
                aliases.add(alias_root + "/" + relative)
        elif path and not path.startswith("/"):
            aliases.add(root + "/" + path)
    return aliases


def record(records, name, status):
    if not name:
        return
    records.setdefault(name, set()).add(status)


def record_title(records, file_name, title, status, separator, workdir=TESTBED):
    """Record one reported test under every file spelling, both joined and bare."""
    if not title:
        return
    aliases = path_aliases(file_name, workdir) if file_name else [""]
    for alias in aliases:
        if alias:
            record(records, alias + separator + title, status)
        record(records, title, status)


def jest_records(text, workdir=TESTBED):
    """Jest's JSON report: ``testResults[].name`` plus each assertion's ``fullName`` and ``title``."""
    payload = json_object_around(text, '"numFailedTestSuites"')
    if payload is None or not isinstance(payload.get("testResults"), list):
        return {}, False
    records = {}
    for suite in payload["testResults"]:
        if not isinstance(suite, dict):
            continue
        file_name = str(suite.get("name") or "")
        for assertion in suite.get("assertionResults") or ():
            if not isinstance(assertion, dict):
                continue
            status = str(assertion.get("status") or "")
            if status not in ("passed", "failed"):
                continue
            for title in (assertion.get("fullName"), assertion.get("title")):
                record_title(records, file_name, str(title or ""), status, "->", workdir)
    return records, True


def mocha_records(text, workdir=TESTBED):
    """Mocha's JSON report: ``fullTitle`` and usually a ``file``, with the status per reporter."""
    payload = json_object_around(text, '"stats"')
    if payload is None:
        return {}, False
    passes = payload.get("passes") if isinstance(payload.get("passes"), list) else []
    failures = payload.get("failures") if isinstance(payload.get("failures"), list) else []
    # The reporters disagree about where the status lives: Mocha's own JSON lists passing and failing
    # tests in separate arrays and leaves its ``tests`` entries statusless, while a repository's own
    # reporter, such as Material-UI's, lists every test once in ``tests`` with the status on the entry.
    reported = [(test, "passed") for test in passes] + [(test, "failed") for test in failures]
    if isinstance(payload.get("tests"), list):
        for test in payload["tests"]:
            if isinstance(test, dict) and test.get("status") in TEST_STATUSES:
                reported.append((test, test["status"]))
    records = {}
    for test, status in reported:
        if not isinstance(test, dict):
            continue
        title = str(test.get("fullTitle") or "")
        file_name = str(test.get("file") or "")
        record_title(records, file_name, title, status, "->", workdir)
        if file_name and title:
            for alias in path_aliases(file_name, workdir):
                record(records, alias + " " + title, status)
    return records, True


def tap_records(text, _workdir=TESTBED):
    """TAP output: ``ok <n> <name>``, which the release records with the plan number included."""
    records = {}
    found = False
    for line in strip_ansi(text).splitlines():
        match = TAP.match(line.strip())
        if match is None:
            continue
        found = True
        status = "passed" if match.group(1) == "ok" else "failed"
        number, name = match.group(2), match.group(3).strip()
        if name:
            record(records, number + " " + name, status)
            record(records, name, status)
    return records, found


def bazel_records(text, _workdir=TESTBED):
    """Bazel's summary names a target ``//path:target``, which the release records as ``/path:target``."""
    records = {}
    found = False
    cleaned = strip_ansi(text)
    for pattern in (BAZEL_STATUS, BAZEL_SUMMARY):
        for match in pattern.finditer(cleaned):
            target, verdict = match.group(1), match.group(2)
            if verdict in ("NO STATUS", "TIMEOUT"):
                continue
            found = True
            status = "passed" if verdict == "PASSED" else "failed"
            record(records, target, status)
            record(records, target[1:] if target.startswith("//") else target, status)
    return records, found


PARSERS = {
    "jest": jest_records,
    "mocha": mocha_records,
    "tap": tap_records,
    "bazel": bazel_records,
}


def observed_records(text, preferred, workdir=TESTBED):
    """Read the row's runner report, trying the repository's own runner before any other.

    A row's repository fixes its runner, so the first parser that finds a report is the one that graded
    the run. The others exist because a repository's runner can also emit another runner's report, such
    as Mocha's TAP output, when the test command selects it.
    """
    ordered = [preferred] + [name for name in PARSERS if name != preferred]
    for name in ordered:
        records, found = PARSERS[name](text, workdir)
        if found:
            return records
    return {}


def write_text(path, text):
    directory = os.path.dirname(path)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, "w") as handle:
        handle.write(text)


def write_reward(log_dir, reward, report_lines):
    write_text(os.path.join(log_dir, "reward.txt"), "{reward}\n".format(reward=reward))
    write_text(os.path.join(log_dir, "control_report.txt"), "\n".join(report_lines) + ("\n" if report_lines else ""))


def test_patch_paths(patch):
    """The paths a unified diff rewrites, from its ``diff --git a/... b/...`` headers."""
    paths = []
    for line in patch.splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line[len("diff --git ") :].split()
        if len(parts) != 2:
            continue
        candidate = parts[1][2:] if parts[1].startswith("b/") else parts[1]
        if candidate and candidate not in paths:
            paths.append(candidate)
    return paths


def run(command, cwd=None, timeout_seconds=None):
    """Run ``command``, returning its (exit status, combined output).

    Output is read while the command runs, so a command that prints more than a pipe buffer still
    exits, and a command that outlives ``timeout_seconds`` reports what it printed before it was
    stopped as status 124.
    """
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
        )
    except OSError:
        return 127, ""
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        # A test runner leaves children behind that hold the pipe open, so signal the whole group;
        # the command runs in its own session, which makes the group safe to kill.
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except OSError:
            process.kill()
        output, _ = process.communicate()
        return 124, output.decode("utf-8", "replace")
    return process.returncode, output.decode("utf-8", "replace")


def restore_test_files(workdir, commit, paths, report):
    """Put every path the test patch rewrites back to the tree the task started on."""
    for path in paths:
        status, _ = run(["git", "-C", workdir, "cat-file", "-e", commit + ":" + path])
        if status == 0:
            restored, _ = run(["git", "-C", workdir, "checkout", "--force", commit, "--", path])
            if restored != 0:
                report.append("could not restore {path} from {commit}".format(path=path, commit=commit))
            continue
        absolute = os.path.join(workdir, path)
        if os.path.exists(absolute):
            os.remove(absolute)
            report.append("removed the untracked test file {path}".format(path=path))


def apply_patch(workdir, patch, report):
    if not patch.strip():
        report.append("the released test patch is empty")
        return False
    write_text(TEST_PATCH_FILE, patch)
    status, output = run(["git", "-C", workdir, "apply", "--whitespace=nowarn", TEST_PATCH_FILE])
    if status == 0:
        return True
    status, output = run(["patch", "-p1", "--batch", "--fuzz=5", "-i", TEST_PATCH_FILE], cwd=workdir)
    if status == 0:
        return True
    report.append("the released test patch does not apply to the started tree")
    report.extend(output.splitlines()[:5])
    return False


def suite_command(command, timeout_seconds):
    """Bound the suite with ``timeout`` when the image has it."""
    status, _ = run(["/bin/sh", "-c", "command -v timeout >/dev/null 2>&1"])
    if status == 0:
        return ["timeout", "--kill-after=30", str(int(timeout_seconds)), "bash", "-c", command]
    return ["bash", "-c", command]


def output_head(output):
    """The head of the suite output, so a failed control reports what the runner said."""
    lines = output.splitlines()[:OUTPUT_HEAD_LINES]
    head = "\n".join(lines)
    return head[:OUTPUT_HEAD_CHARS]


def main():
    tests_dir = sys.argv[1] if len(sys.argv) > 1 else "/tests"
    workdir = sys.argv[2] if len(sys.argv) > 2 else TESTBED
    log_dir = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_LOG_DIR
    with open(os.path.join(tests_dir, "config.json")) as handle:
        config = json.load(handle)
    fail_to_pass = [str(value) for value in config["fail_to_pass"]]
    pass_to_pass = [str(value) for value in config["pass_to_pass"]]

    record_path = str(config["base_commit_file"])
    starting_commit = str(config["base_commit"])
    recorded = ""
    if os.path.exists(record_path):
        with open(record_path) as handle:
            recorded = handle.read().strip()
        if recorded and recorded != "missing":
            starting_commit = recorded

    test_patch = str(config["test_patch"])
    report = []
    if recorded and recorded not in ("", "missing", str(config["base_commit"])):
        report.append(
            "the image's checkout is {}, not the released {}; grading the tree the release built".format(
                recorded, config["base_commit"]
            )
        )
    has_git = os.path.isdir(os.path.join(workdir, ".git"))
    if has_git:
        restore_test_files(workdir, starting_commit, test_patch_paths(test_patch), report)
    else:
        report.append(
            "no git checkout at {workdir}; applying the hidden tests without restoring the tree".format(workdir=workdir)
        )
    if not apply_patch(workdir, test_patch, report):
        report.insert(0, "the hidden tests could not be applied, so the row is unresolved")
        finish(log_dir, 0, report)
        return 0

    status, output = run(
        suite_command(str(config["test_command"]), float(config.get("timeout_seconds") or 1200)), cwd=workdir
    )
    write_text(os.path.join(log_dir, "test_output.txt"), output)

    observed = observed_records(
        output, str(config.get("parser") or "mocha"), str(config.get("workdir") or TESTBED)
    )
    passed = set(name for name, statuses in observed.items() if "passed" in statuses and "failed" not in statuses)
    failed = set(name for name, statuses in observed.items() if "failed" in statuses)
    missing = [name for name in fail_to_pass if name not in passed]
    broken = [name for name in pass_to_pass if name in failed]
    report.extend("F2P\tmissing\t{name}".format(name=name) for name in missing)
    report.extend("P2P\tfailed\t{name}".format(name=name) for name in broken)
    if missing or broken:
        report.append(
            "suite exit {status}; observed {passed} passed and {failed} failed ids".format(
                status=status, passed=len(passed), failed=len(failed)
            )
        )
        report.append("--- suite output head ---")
        report.extend(output_head(output).splitlines())
    finish(log_dir, 1 if fail_to_pass and not missing and not broken else 0, report)
    return 0


def finish(log_dir, reward, report):
    write_reward(log_dir, reward, report)
    sys.stdout.write("\n".join(report) + "\n")


if __name__ == "__main__":
    sys.exit(main())
