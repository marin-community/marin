# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Mode cascade: grade a NeMo Cascade-2 terminal answer with its source scorer.

The task stages the row's grading fields as ``contract.json`` below ``tests/``; the spec names
that file. The scorers live in ``verifyit.modes.cascade_scorers`` and run without their HTTP
server, preserving each agent's parsing and reward exactly: MCQA its boxed/regex letter
extraction, structured outputs their strict schema transformation and format parsers, math the
primary server configuration's boxed-answer gate and disabled judge fallback.
"""

import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_contract, read_output, scored
from verifyit.modes.cascade_scorers import math_with_judge, mcqa, structured_outputs
from verifyit.spec import CascadeSpec

MATH_TIMEOUT = 10.0
"""The source scorer's child-process limit for a math-verify comparison."""

MCQA_AGENT = "mcqa_simple_agent"
STRUCTURED_OUTPUTS_AGENT = "structured_outputs_simple_agent"
MATH_AGENT = "math_with_judge_simple_agent"


def _mcqa_request(answer: str, contract: dict[str, Any]) -> Any:
    # The MCQA scorer validates its request record with pydantic; import it here so a
    # grading deployment without the schema extra can still import the mode module.
    from pydantic import BaseModel  # noqa: PLC0415

    class Reply(BaseModel):
        output_text: str

    class McqaRequest(BaseModel):
        """The source scorer's input fields; its output metadata is not a reward input."""

        options: list[dict[str, str | None]]
        expected_answer: str
        grading_mode: str = "strict_single_letter_boxed"
        template_metadata: dict[str, Any] | None = None
        response: Reply

    return McqaRequest.model_validate({**contract, "response": {"output_text": answer}})


def _agent(contract: dict[str, Any]) -> str:
    agent = contract.get("agent_ref")
    if not isinstance(agent, dict) or not isinstance(agent.get("name"), str):
        raise InvalidTask("cascade contract carries no agent_ref.name")
    return agent["name"]


def _required(contract: dict[str, Any], *names: str) -> None:
    """Reject a contract missing a field its scorer reads."""
    missing = [name for name in names if name not in contract]
    if missing:
        raise InvalidTask(f"cascade contract is missing its {', '.join(missing)} field(s)")


def _score_mcqa(answer: str, contract: dict[str, Any]) -> float:
    server = mcqa.MCQAResourcesServer(SimpleNamespace(grading_mode=None))
    return server._programmatic_score(_mcqa_request(answer, contract)).reward


def _score_structured_outputs(answer: str, contract: dict[str, Any]) -> float:
    server = structured_outputs.StructuredOutputsResourcesServer(SimpleNamespace(xml_coerce_types=True))
    reward, error_type, _ = server.evaluate_structured_output_response(
        contract["schema_type"], contract["schema_str"], answer
    )
    # A schema the contract itself cannot parse is a task defect, not a wrong answer.
    if error_type == "schema_error":
        raise InvalidTask(f"cascade contract carries an unparseable {contract['schema_type']} schema")
    return reward


def _score_math(answer: str, contract: dict[str, Any]) -> float:
    # The primary math_with_judge.yaml selects should_use_judge=false and the default
    # format_tolerant_answer_extraction=false. Preserve its required boxed-answer gate.
    candidate = math_with_judge._extract_last_boxed_answer(answer)
    if candidate is None or not candidate.strip():
        return 0.0
    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(
        target=math_with_judge._run_math_verify_in_subprocess,
        args=(contract["expected_answer"], answer, writer),
    )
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


def grade(spec: CascadeSpec, tests_dir: Path, workspace: Path) -> Reward:
    empty_output_policy(spec)
    contract = read_contract(spec, tests_dir)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    agent = _agent(contract)
    if agent == MCQA_AGENT:
        scorer, fields = _score_mcqa, ("options", "expected_answer")
    elif agent == STRUCTURED_OUTPUTS_AGENT:
        scorer, fields = _score_structured_outputs, ("schema_type", "schema_str")
    elif agent == MATH_AGENT:
        scorer, fields = _score_math, ("expected_answer",)
    else:
        raise InvalidTask(f"unsupported Cascade terminal grader: {agent}")
    _required(contract, *fields)
    # A scorer crash after validation is an infrastructure fault, not a task defect.
    return scored(scorer(text, contract))
