# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Mode litmus: grade a Nemotron litmus-bench answer with its source scorer.

The task stages the row's extraction and reward fields as ``contract.json`` below ``tests/``;
the spec names that file. The scorer is ``verifyit.modes.litmus_score`` and preserves its
extraction and reward rules: the answer is located by the row's ``output_regex`` or
``answer_format`` wrapper (double parentheses when neither is declared), then coerced by
``answer_type`` and compared with the row's ``match`` rule at the server's default tolerances.
"""

import json
from pathlib import Path
from typing import Any

from verifyit.file_ops.read import read_text
from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.modes import litmus_score
from verifyit.spec import LitmusSpec


def _load_contract(spec: LitmusSpec, tests_dir: Path) -> dict[str, Any]:
    """The row's grading fields, staged as one finite-JSON object; anything else is a task defect."""
    try:
        contract = json.loads(read_text(tests_dir / spec.contract))
        json.dumps(contract, allow_nan=False)
    except (OSError, ValueError) as error:
        raise InvalidTask(f"grading contract is not finite JSON: {tests_dir / spec.contract}") from error
    if not isinstance(contract, dict):
        raise InvalidTask(f"grading contract is not an object: {tests_dir / spec.contract}")
    return contract


def grade(spec: LitmusSpec, tests_dir: Path, workspace: Path) -> Reward:
    empty_output_policy(spec)
    contract = _load_contract(spec, tests_dir)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    answer_type = contract.get("answer_type")
    if not isinstance(answer_type, str):
        raise InvalidTask("litmus contract carries no answer_type")
    try:
        resolved = litmus_score.resolve_answer_type(answer_type)
        predicted = litmus_score.extract_predicted_value(
            text,
            resolved,
            output_regex=contract.get("output_regex"),
            answer_format=contract.get("answer_format"),
        )
        reward = litmus_score.compute_reward(
            predicted, contract["expected_answer"], resolved, match=contract.get("match")
        )
    except KeyError as error:
        raise InvalidTask(f"litmus contract is missing its {error.args[0]} field") from error
    except ValueError as error:
        raise InvalidTask(f"litmus contract is invalid: {error}") from error
    return scored(float(reward))
