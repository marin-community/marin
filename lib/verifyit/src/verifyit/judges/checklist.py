# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judge a reply against a rubric of independent yes or no criteria."""

from collections.abc import Mapping, Sequence
from typing import Any

from verifyit.judges import JUDGE_REQUEST_TIMEOUT
from verifyit.spec import RUBRIC_CHECKLIST, EmptyOutputPolicy, JudgeSpec, StripReasoningBlocks

CHECKLIST_CONTEXT = "multichallenge_context.json"
"""The name a converter stages this checklist's context under; it is opaque to the judge."""


def checklist_criteria(criteria: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """The checklist criterion for each ``(question, expected verdict)`` pair.

    Raises ``ValueError`` for an empty question or a verdict outside ``YES``/``NO``, so the
    converter can reject the row as a source defect.
    """
    rendered = []
    for question, expected in criteria:
        if not isinstance(question, str) or not question.strip() or not isinstance(expected, str):
            raise ValueError("checklist criteria require a question and verdict")
        expected = expected.upper()
        if expected not in {"YES", "NO"}:
            raise ValueError(f"Unsupported expected verdict {expected!r}")
        polarity = "does" if expected == "YES" else "does not"
        rendered.append(
            f"The correct verdict for {question!r} is {expected}: the candidate response {polarity} satisfy this "
            "criterion. Score this requirement from the response itself, not from the expected-verdict text."
        )
    return tuple(rendered)


def checklist_spec(
    rubric: Sequence[tuple[str, str]],
    *,
    model: str,
    request_timeout: float = JUDGE_REQUEST_TIMEOUT,
) -> JudgeSpec:
    """Score every ``(question, expected verdict)`` rubric entry against the complete conversation."""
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
