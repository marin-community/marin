# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve a row's declared test ids from the log its own parser produces.

The resolution rule is the source evaluator's: an id resolves to its exact key in the parsed
statuses, or, for a legacy id whose parameter brackets never balance, to a status key whose first
token matches when every such key carries the same status. A row is resolved when every
``FAIL_TO_PASS`` id passes, every ``PASS_TO_PASS`` id has a result and none failed. Exiting nonzero
on an unresolved row makes the exit-code reward score an unapplied patch or a broken build as zero.
"""

import json
import os
import sys
from pathlib import Path

REPORT_LIST_LIMIT = 20


def load_parser(tests: str):
    """The row's own ``parser(log)`` callable from the module staged beside this script.

    The source writes its parser with annotations such as ``dict[str, str]``, which a 3.8 image
    cannot evaluate at definition time, so the module is compiled under postponed annotations.
    """
    source = Path(tests, "log_parser.py").read_text(encoding="utf-8")
    namespace: dict[str, object] = {}
    exec(compile("from __future__ import annotations\n" + source, "log_parser.py", "exec"), namespace)
    parser = namespace["parser"]
    if not callable(parser):
        raise TypeError("log_parser.py defines no parser callable")
    return parser


def resolve_test_case(case, statuses):
    """The key in ``statuses`` that carries ``case``'s result, or ``None``."""
    if case in statuses:
        return case
    if case.count("[") > case.count("]"):
        matches = [key for key in statuses if key.split(maxsplit=1)[0] == case]
        if matches and len({statuses[key] for key in matches}) == 1:
            return matches[0]
    return None


def evaluate(config, log, parser):
    """The source evaluator's verdict for one row: its id resolutions and whether the row resolved."""
    statuses = {str(key): str(value) for key, value in parser(log).items()}
    fail_to_pass = list(config["FAIL_TO_PASS"])
    pass_to_pass = list(config["PASS_TO_PASS"])
    keys = {test: resolve_test_case(test, statuses) for test in set(fail_to_pass) | set(pass_to_pass)}

    def passed(test):
        key = keys[test]
        return key is not None and "pass" in statuses[key].lower()

    def failed(test):
        key = keys[test]
        return key is not None and "fail" in statuses[key].lower()

    f2p_passed = [test for test in fail_to_pass if passed(test)]
    f2p_subset = set(fail_to_pass).issubset(set(f2p_passed)) or len(f2p_passed) == len(fail_to_pass)
    resolved = (
        bool(fail_to_pass)
        and all(keys[test] is not None for test in pass_to_pass)
        and not any(failed(test) for test in fail_to_pass)
        and not any(failed(test) for test in pass_to_pass)
        and f2p_subset
    )
    return {
        "resolved": resolved,
        "parsed_statuses": len(statuses),
        "fail_to_pass": {
            "success": f2p_passed,
            "failure": [test for test in fail_to_pass if failed(test)],
            "unresolved": [test for test in fail_to_pass if keys[test] is None],
        },
        "pass_to_pass": {
            "success": [test for test in pass_to_pass if passed(test)],
            "failure": [test for test in pass_to_pass if failed(test)],
            "unresolved": [test for test in pass_to_pass if keys[test] is None],
        },
    }


def main() -> int:
    config_path, log_path = sys.argv[1], sys.argv[2]
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    log = Path(log_path).read_text(encoding="utf-8", errors="replace")
    report = evaluate(config, log, load_parser(os.environ.get("SWEBENCH_TESTS", "/tests")))
    printable = dict(report)
    for field in ("fail_to_pass", "pass_to_pass"):
        printable[field] = {key: value[:REPORT_LIST_LIMIT] for key, value in report[field].items()}
    print(json.dumps(printable, sort_keys=True))
    return 0 if report["resolved"] else 1


if __name__ == "__main__":
    sys.exit(main())
