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

import math
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_contract, read_output, scored
from verifyit.modes import litmus_score
from verifyit.spec import LitmusSpec


def _validate_contract(contract: dict) -> None:
    answer_type = contract.get("answer_type")
    if not isinstance(answer_type, str):
        raise InvalidTask("litmus contract carries no answer_type")
    try:
        resolved = litmus_score.resolve_answer_type(answer_type)
        litmus_score.resolve_reward_rule(resolved, contract.get("match"))
        if "expected_answer" not in contract:
            raise KeyError("expected_answer")
        output_regex = contract.get("output_regex")
        if output_regex is not None:
            if not isinstance(output_regex, str):
                raise ValueError("output_regex must be a string")
            litmus_score.extract_predicted_value("", resolved, output_regex=output_regex)
        answer_format = contract.get("answer_format")
        if answer_format is not None:
            if not isinstance(answer_format, str):
                raise ValueError("answer_format must be a string")
            litmus_score.extract_predicted_value("", resolved, answer_format=answer_format)
    except KeyError as error:
        raise InvalidTask(f"litmus contract is missing its {error.args[0]} field") from error
    except ValueError as error:
        raise InvalidTask(f"litmus contract is invalid: {error}") from error


def _score_contract(contract: dict, text: str) -> Reward:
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


def grade(spec: LitmusSpec, tests_dir: Path, workspace: Path) -> Reward:
    empty_output_policy(spec)
    contract = spec.inline_contract if spec.inline_contract is not None else read_contract(spec, tests_dir)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return _score_contract(contract, text)


def validate_litmus(spec: LitmusSpec) -> None:
    empty_output_policy(spec)
    if spec.inline_contract is not None:
        _validate_contract(spec.inline_contract)


def grade_litmus_candidate(spec: LitmusSpec, candidate: str) -> Reward:
    empty_output_policy(spec)
    if spec.inline_contract is None:
        raise InvalidTask("in-process litmus grading requires inline_contract")
    _validate_contract(spec.inline_contract)
    if not candidate.strip():
        return scored(0.0, reason="no_output")
    return _score_contract(spec.inline_contract, candidate)
