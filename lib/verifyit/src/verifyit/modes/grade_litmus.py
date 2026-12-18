# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Mode litmus: grade a Nemotron litmus-bench answer with its source scorer.

The task stages the row's extraction and reward fields as ``contract.json`` below ``tests/``;
the spec names that file. The scorer is ``verifyit.modes.litmus_score`` and preserves its
extraction and reward rules: the answer is located by the row's ``output_regex`` or
``answer_format`` wrapper (double parentheses when neither is declared), then coerced by
``answer_type`` and compared with the row's ``match`` rule at the server's default tolerances.
The verdict detail records the extracted value, the expected answer and the rule applied.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_contract, read_output, scored
from verifyit.modes import litmus_score
from verifyit.spec import LitmusSpec


def validate_litmus(spec: LitmusSpec) -> None:
    empty_output_policy(spec)
    if not spec.contract.strip():
        raise InvalidTask("litmus contract path must be nonempty")


def _grade_litmus_contract(contract: Mapping[str, Any], text: str) -> Reward:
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
        rule_name, rule_params = litmus_score.resolve_reward_rule(resolved, contract.get("match"))
    except KeyError as error:
        raise InvalidTask(f"litmus contract is missing its {error.args[0]} field") from error
    except ValueError as error:
        raise InvalidTask(f"litmus contract is invalid: {error}") from error
    # Verdict detail must serialize as strict JSON, so a NaN or infinite extraction is kept as text.
    if isinstance(predicted, float) and not math.isfinite(predicted):
        predicted = str(predicted)
    return scored(
        float(reward),
        extracted=predicted,
        expected=contract["expected_answer"],
        rule={"rule": rule_name, **rule_params},
    )


def grade_litmus_resource_candidate(spec: LitmusSpec, candidate: str, contract_data: bytes) -> Reward:
    """Grade answer text against a Litmus contract supplied as UTF-8 JSON bytes."""
    validate_litmus(spec)
    try:
        contract = json.loads(contract_data.decode())
        json.dumps(contract, allow_nan=False)
    except (UnicodeDecodeError, ValueError) as error:
        raise InvalidTask(f"grading contract is not finite JSON: {spec.contract}") from error
    if not isinstance(contract, dict):
        raise InvalidTask(f"grading contract is not an object: {spec.contract}")
    return _grade_litmus_contract(contract, candidate)


def grade(spec: LitmusSpec, tests_dir: Path, workspace: Path) -> Reward:
    validate_litmus(spec)
    contract = read_contract(spec, tests_dir)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return _grade_litmus_contract(contract, text)
