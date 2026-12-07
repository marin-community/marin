# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a solution using the source's own environment and check().

The namespace is the source's own runtime: the native ``prompt`` field is the functional
preamble (imports plus the ListNode/TreeNode helpers and constants), compiled in every
native row; the candidate's last fenced block carries the complete solution class. The
truncated ``starter_code`` stays in the config as provenance and is never executed.
"""

import json
import re
import traceback
from dataclasses import dataclass

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


class HarnessDefect(Exception):
    """The source harness itself cannot run; an infrastructure error, never a reward."""


@dataclass(frozen=True)
class HarnessConfig:
    """The shipped execution inputs and private source provenance."""

    preamble: str
    entry_point: str
    test_source: str
    starter_code: str
    task_id: str

    @classmethod
    def from_json(cls, text: str) -> "HarnessConfig":
        data = json.loads(text)
        preamble = data["preamble"]
        entry_point = data["entry_point"]
        test_source = data["test_source"]
        if not all(isinstance(value, str) for value in (preamble, entry_point, test_source)):
            raise HarnessDefect("The source preamble, entry point and test source must be strings")
        return cls(preamble, entry_point, test_source, data["starter_code"], data["task_id"])


def harness_reward(config: HarnessConfig, answer_text: str) -> int:
    """1 when every shipped harness assertion passes; 0 on candidate-code failures.

    Raises :class:`HarnessDefect` when the source preamble or harness definition cannot load.
    Failures during candidate execution or check(candidate) score 0 and retain a traceback.
    """
    namespace: dict = {}
    try:
        exec(config.preamble, namespace)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        raise HarnessDefect(f"the source preamble fails to execute: {error}") from None
    blocks = CODE_BLOCK.findall(answer_text)
    code = blocks[-1] if blocks else answer_text
    try:
        exec(code, namespace)
        candidate = eval(config.entry_point, namespace)
    except Exception:
        traceback.print_exc()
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
        traceback.print_exc()
        return 0
    return 1
