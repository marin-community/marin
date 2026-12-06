# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode litmus: grade a Nemotron litmus-bench answer with its vendored source scorer.

The task stages the family's scorer under ``tests/`` plus the row's extraction and reward fields
as ``contract.json``; the spec names the staged locations. The mode loads the staged scorer and
preserves its extraction and reward rules: the answer is located by the row's ``output_regex`` or
``answer_format`` wrapper (double parentheses when neither is declared), then coerced by
``answer_type`` and compared with the row's ``match`` rule at the server's default tolerances.
"""

from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import LitmusSpec
from verifyit.vendored import staged_contract, staged_scorer


def grade(spec: LitmusSpec, tests_dir: Path, workspace: Path) -> Reward:
    empty_output_policy(spec)
    contract = staged_contract(tests_dir / spec.contract)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    litmus = staged_scorer(tests_dir / spec.scorers, "litmus_score")
    answer_type = contract.get("answer_type")
    if not isinstance(answer_type, str):
        raise InvalidTask("litmus contract carries no answer_type")
    try:
        resolved = litmus.resolve_answer_type(answer_type)
        predicted = litmus.extract_predicted_value(
            text,
            resolved,
            output_regex=contract.get("output_regex"),
            answer_format=contract.get("answer_format"),
        )
        reward = litmus.compute_reward(predicted, contract["expected_answer"], resolved, match=contract.get("match"))
    except KeyError as error:
        raise InvalidTask(f"litmus contract is missing its {error.args[0]} field") from error
    except ValueError as error:
        raise InvalidTask(f"litmus contract is invalid: {error}") from error
    return scored(float(reward))
