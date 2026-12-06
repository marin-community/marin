# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode cascade: grade a NeMo Cascade-2 terminal answer with its vendored source scorer.

The task stages the family's scorers under ``tests/`` plus the row's grading fields as
``contract.json``; the spec names the staged locations. The mode loads the staged scorer the
contract's agent names and runs it without its HTTP server, preserving the agent's parsing and
reward exactly: MCQA its boxed/regex letter extraction, structured outputs their strict schema
transformation and format parsers, math the primary server configuration's boxed-answer gate and
disabled judge fallback.
"""

import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import CascadeSpec
from verifyit.vendored import staged_contract, staged_scorer

MATH_TIMEOUT = 10.0
"""The source scorer's child-process limit for a math-verify comparison."""

MCQA_AGENT = "mcqa_simple_agent"
STRUCTURED_OUTPUTS_AGENT = "structured_outputs_simple_agent"
MATH_AGENT = "math_with_judge_simple_agent"


def _mcqa_request(answer: str, contract: dict[str, Any]) -> Any:
    """The scorer's request record: the source input fields plus the reply text.

    Pydantic stays a lazy import so the mode module carries no extra dependency.
    """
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


def _score_mcqa(directory: Path, answer: str, contract: dict[str, Any]) -> float:
    mcqa = staged_scorer(directory, "mcqa")
    server = mcqa.MCQAResourcesServer(SimpleNamespace(grading_mode=None))
    return server._programmatic_score(_mcqa_request(answer, contract)).reward


def _score_structured_outputs(directory: Path, answer: str, contract: dict[str, Any]) -> float:
    structured = staged_scorer(directory, "structured_outputs")
    server = structured.StructuredOutputsResourcesServer(SimpleNamespace(xml_coerce_types=True))
    reward, _, _ = server.evaluate_structured_output_response(contract["schema_type"], contract["schema_str"], answer)
    return reward


def _score_math(directory: Path, answer: str, contract: dict[str, Any]) -> float:
    # The primary math_with_judge.yaml selects should_use_judge=false and the default
    # format_tolerant_answer_extraction=false. Preserve its required boxed-answer gate.
    math_with_judge = staged_scorer(directory, "math_with_judge")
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
    contract = staged_contract(tests_dir / spec.contract)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    directory = tests_dir / spec.scorers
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
    return scored(scorer(directory, text, contract))
