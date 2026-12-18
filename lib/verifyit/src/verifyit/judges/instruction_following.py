# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judge the instructions a deterministic registry cannot measure exactly.

The deterministic IFEval constraints still gate the judge; the semantic ones become one checklist
criterion each, phrased as the instruction and its parameters. The converter stages the conversation
at :data:`INSTRUCTION_CONTEXT`.
"""

import json

from verifyit.judges import JUDGE_REQUEST_TIMEOUT
from verifyit.spec import (
    RUBRIC_CHECKLIST,
    Constraint,
    EmptyOutputPolicy,
    JudgeSpec,
    StripReasoningBlocks,
)

INSTRUCTION_CONTEXT = "instruction_context.json"
INSTRUCTION_SEMANTIC_CRITERION = (
    "The candidate substantively answers the latest unresolved user request using the complete conversation, without "
    "contradicting prior user requirements or inventing missing context. Formal style and formatting constraints are "
    "checked separately; judge the requested content, relevance, and multi-turn consistency here."
)
SEMANTIC_INSTRUCTION_CONSTRAINTS = frozenset(
    {
        "count:count_unique",
        "detectable_format:bigram_wrapping",
        "language:response_language",
        "letters:letter_counting",
    }
)

def instruction_following_spec(
    constraints: tuple[Constraint, ...],
    *,
    model: str,
    request_timeout: float = JUDGE_REQUEST_TIMEOUT,
) -> JudgeSpec:
    """Judge the semantic constraints a source marks as unrepresentable as deterministic checks.

    The deterministic constraints stay IFEval checks that gate the judge; the semantic ones become
    one checklist criterion each, phrased as the instruction and its parameters. The converter
    stages the conversation at :data:`INSTRUCTION_CONTEXT`.
    """
    deterministic = tuple(constraint for constraint in constraints if constraint.name not in SEMANTIC_INSTRUCTION_CONSTRAINTS)
    semantic = tuple(
        "The candidate satisfies the instruction "
        f"{constraint.name!r} with parameters {json.dumps(constraint.params, ensure_ascii=False, sort_keys=True)} "
        "as expressed in the public conversation. Judge the actual requirement; do not use a lexical approximation."
        for constraint in constraints
        if constraint.name in SEMANTIC_INSTRUCTION_CONSTRAINTS
    )
    return JudgeSpec(
        criteria=(INSTRUCTION_SEMANTIC_CRITERION, *semantic),
        question="Evaluate the candidate as the next assistant response in this conversation.",
        context=INSTRUCTION_CONTEXT,
        constraints=deterministic,
        rubric=RUBRIC_CHECKLIST,
        model=model,
        candidate_steps=(StripReasoningBlocks(),),
        request_timeout=request_timeout,
        empty_output=EmptyOutputPolicy.GRADE,
    )
