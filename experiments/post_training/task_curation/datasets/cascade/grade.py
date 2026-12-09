# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the source NeMo terminal-answer graders without their HTTP server."""

import json
import multiprocessing
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agents import (
    MATH_WITH_JUDGE_AGENT,
    MCQA_AGENT,
    STRUCTURED_OUTPUTS_AGENT,
    SUPPORTED_AGENTS,
)
from math_with_judge import _extract_last_boxed_answer, _run_math_verify_in_subprocess
from mcqa import MCQAResourcesServer
from pydantic import BaseModel
from structured_outputs import StructuredOutputsResourcesServer

MATH_TIMEOUT = 10.0


class Reply(BaseModel):
    output_text: str


class AgentRef(BaseModel):
    name: str


class TerminalContract(BaseModel):
    """The reply path the runtime writes and the agent that grades it."""

    agent_ref: AgentRef
    answer_path: str


class McqaContract(TerminalContract):
    """The fields the source MCQA scorer reads; its output metadata is not a reward input."""

    options: list[dict[str, str | None]]
    expected_answer: str
    grading_mode: str = "strict_single_letter_boxed"
    template_metadata: dict[str, Any] | None = None


class StructuredOutputsContract(TerminalContract):
    """The schema the source structured-output scorer transforms the reply into."""

    schema_type: str
    schema_str: str


class MathContract(TerminalContract):
    """The reference the source math scorer compares a boxed reply against."""

    expected_answer: str


class McqaRequest(BaseModel):
    """The source scorer's input fields; its output metadata is not a reward input."""

    options: list[dict[str, str | None]]
    expected_answer: str
    grading_mode: str
    template_metadata: dict[str, Any] | None
    response: Reply


def _mcqa_reward(answer: str, contract: McqaContract) -> float:
    server = MCQAResourcesServer(SimpleNamespace(grading_mode=None))
    request = McqaRequest(
        options=contract.options,
        expected_answer=contract.expected_answer,
        grading_mode=contract.grading_mode,
        template_metadata=contract.template_metadata,
        response=Reply(output_text=answer),
    )
    return server._programmatic_score(request).reward


def _structured_outputs_reward(answer: str, contract: StructuredOutputsContract) -> float:
    server = StructuredOutputsResourcesServer(SimpleNamespace(xml_coerce_types=True))
    reward, _, _ = server.evaluate_structured_output_response(contract.schema_type, contract.schema_str, answer)
    return reward


def _math_reward(answer: str, contract: MathContract) -> float:
    # The primary math_with_judge.yaml selects should_use_judge=false and the default
    # format_tolerant_answer_extraction=false. Preserve its required boxed-answer gate.
    candidate = _extract_last_boxed_answer(answer)
    if candidate is None or not candidate.strip():
        return 0.0
    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_run_math_verify_in_subprocess, args=(contract.expected_answer, answer, writer))
    process.start()
    writer.close()
    try:
        if not reader.poll(MATH_TIMEOUT):
            return 0.0
        reward, _ = reader.recv()
        return reward
    finally:
        reader.close()
        if process.is_alive():
            process.terminate()
        process.join()


_GRADERS: dict[str, tuple[type[TerminalContract], Callable[[str, Any], float]]] = {
    MCQA_AGENT: (McqaContract, _mcqa_reward),
    STRUCTURED_OUTPUTS_AGENT: (StructuredOutputsContract, _structured_outputs_reward),
    MATH_WITH_JUDGE_AGENT: (MathContract, _math_reward),
}
assert set(_GRADERS) == set(SUPPORTED_AGENTS), "every shipped Cascade agent needs a terminal grader"


def score(answer: str, contract: dict[str, Any]) -> float:
    agent = TerminalContract.model_validate(contract).agent_ref.name
    if agent not in _GRADERS:
        raise ValueError(f"Unsupported Cascade terminal grader: {agent}")
    contract_type, reward = _GRADERS[agent]
    return reward(answer, contract_type.model_validate(contract))


def main() -> None:
    contract = json.loads(Path("/tests/config.json").read_text())
    print(score(Path(TerminalContract.model_validate(contract).answer_path).read_text(), contract))


if __name__ == "__main__":
    main()
