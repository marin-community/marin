# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared LeetCode harness core: the source's own environment, solution and check().

``harness_reward`` is the single implementation both the shipped grader script and the
converter's reference qualification run, so the CPU check is the grader by construction.
The namespace is the source's own runtime: the native ``prompt`` field is the functional
preamble (imports plus the ListNode/TreeNode helpers and constants), compiled in every
native row; the candidate's last fenced block carries the complete solution class. The
truncated ``starter_code`` stays in the config as provenance and is never executed.
"""

import json
import re
from dataclasses import dataclass


class HarnessDefect(Exception):
    """The source harness itself cannot run; an infrastructure error, never a reward."""


@dataclass(frozen=True)
class HarnessConfig:
    """Executable fields from the shipped grader configuration."""

    preamble: str
    entry_point: str
    test_source: str

    @classmethod
    def from_json(cls, text: str) -> "HarnessConfig":
        data = json.loads(text)
        preamble = data["preamble"]
        entry_point = data["entry_point"]
        test_source = data["test_source"]
        if not all(isinstance(value, str) for value in (preamble, entry_point, test_source)):
            raise HarnessDefect("The source preamble, entry point and test source must be strings")
        return cls(preamble, entry_point, test_source)


def harness_reward(config: HarnessConfig, answer_text: str) -> int:
    """1 when every shipped harness assertion passes; 0 on candidate-code failures.

    Raises :class:`HarnessDefect` when the source's own preamble or ``check()`` harness
    fails to execute — those are source-harness defects, not candidate failures.
    """
    namespace: dict = {}
    try:
        exec(config.preamble, namespace)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        raise HarnessDefect(f"the source preamble fails to execute: {error}") from None
    blocks = re.findall(r"```(?:\w+)?\n(.*?)```", answer_text, re.DOTALL)
    code = blocks[-1] if blocks else answer_text
    try:
        exec(code, namespace)
        candidate = eval(config.entry_point, namespace)
    except Exception:
        return 0
    try:
        exec(config.test_source, namespace)
        check = namespace["check"]
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        raise HarnessDefect(f"the source test harness fails to execute: {error}") from None
    if not callable(check):
        raise HarnessDefect("the source harness defines no callable check(candidate)")
    try:
        check(candidate)
    except Exception:
        return 0
    return 1
