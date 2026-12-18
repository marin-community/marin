# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judge a reply against a rubric of independent yes or no criteria."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from verifyit.judges import JUDGE_REQUEST_TIMEOUT
from verifyit.spec import RUBRIC_CHECKLIST, EmptyOutputPolicy, JudgeSpec, StripReasoningBlocks

CHECKLIST_CONTEXT = "checklist_context.json"

def checklist_criteria(rubric: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The checklist criterion for each source rubric item, which states its expected verdict.

    Raises ``ValueError`` for a rubric item without a question or with an unsupported verdict, so
    the converter can reject the row as a source defect.
    """
    criteria = []
    for item in rubric:
        if not isinstance(item, Mapping):
            raise ValueError("MultiChallenge criteria must be objects")
        question = item.get("question")
        expected = item.get("pass_criteria", "YES")
        if not isinstance(question, str) or not question.strip() or not isinstance(expected, str):
            raise ValueError("MultiChallenge criteria require a question and verdict")
        expected = expected.upper()
        if expected not in {"YES", "NO"}:
            raise ValueError(f"Unsupported expected verdict {expected!r}")
        polarity = "does" if expected == "YES" else "does not"
        criteria.append(
            f"The correct verdict for {question!r} is {expected}: the candidate response {polarity} satisfy this "
            "criterion. Score this requirement from the response itself, not from the expected-verdict text."
        )
    return tuple(criteria)

def checklist_context(
    rubric: Sequence[Mapping[str, Any]],
    source_context: str,
    conversation: Sequence[Mapping[str, Any]],
) -> bytes:
    """The JSON the judge reads at :data:`CHECKLIST_CONTEXT`."""
    return json.dumps(
        {"source_context": source_context, "public_conversation": list(conversation), "rubric": list(rubric)},
        ensure_ascii=False,
        sort_keys=True,
    ).encode()

def checklist_spec(
    rubric: Sequence[Mapping[str, Any]],
    *,
    model: str,
    request_timeout: float = JUDGE_REQUEST_TIMEOUT,
) -> JudgeSpec:
    """Score every source MultiChallenge criterion against the complete conversation."""
    return JudgeSpec(
        criteria=checklist_criteria(rubric),
        question="Evaluate the assistant's final response against the complete conversation.",
        context=CHECKLIST_CONTEXT,
        rubric=RUBRIC_CHECKLIST,
        model=model,
        candidate_steps=(StripReasoningBlocks(),),
        request_timeout=request_timeout,
        empty_output=EmptyOutputPolicy.GRADE,
    )
