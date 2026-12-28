# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned content-review judge contract the MultiChallenge repair QC cites.

A QC record is only valid when its reviewer resolves to a ``JudgeSpec`` defined here. The stable
``judge-spec-<hash>`` id hashes the model, the upstream checkpoint revision, the sampling and the
prompt, so editing this contract mints a new id and an old record stops resolving.
"""

import hashlib
import json
from dataclasses import asdict

from verifyit.spec import JudgeSamplingParams, JudgeSpec

QC_MODEL = "teacher-deepseek-v4.1-flash-1214"
"""The served model id of the #155 DeepSeek teacher that reviews the repaired tasks."""
QC_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
"""The upstream checkpoint the teacher serves: ``deepseek-ai/DeepSeek-V4.1-Flash-1214``."""
QC_ENDPOINT = "/serve/teacher-deepseek"
"""The Iris endpoint that serves the teacher in ``cw-rno2a``."""
QC_MAX_COMPLETION_TOKENS = 4096
QC_REASONING_EFFORT = "low"

QC_PROMPT = """You audit one repaired multi-turn assistant task. The solver sees the conversation and
must write the next assistant reply to the final user message. A hidden checklist then asks an LLM judge
one yes/no question per criterion and requires every answer to be YES.

Check the checklist against the conversation and the final user message. Report one of:
- good: no material issue found.
- some_issues: a concrete but limited concern.
- bad: a material defect prevents fair use.
- unknown: required evidence is missing.

For every criterion, report whether it is still defective:
- none: a reasonable reply that respects the final user message can satisfy it.
- missing_history: it asks for a fact or an earlier turn absent from the conversation.
- rubric_contradicts_user: it requires behaviour the final user message forbids or overrides, or grades
  a constraint that applied only to an earlier, already-answered turn.
- wrong_or_ambiguous_criterion: it contradicts the conversation or cannot be graded consistently.

Do not invent defects. A criterion that asks the reply to recall something the conversation states is
fine. Return one JSON object and nothing else:
{"verdict": "good", "missing_history": {"flag": false, "reason": ""},
 "criteria": [{"index": 0, "pattern": "none", "reason": ""}],
 "summary": ""}
Include exactly one criteria entry per checklist index, in order."""

QC_JUDGE = JudgeSpec(
    model=QC_MODEL,
    system_prompt=QC_PROMPT,
    sampling=JudgeSamplingParams(),
    max_completion_tokens=QC_MAX_COMPLETION_TOKENS,
    reasoning_effort=QC_REASONING_EFFORT,
)
"""The pinned reviewer contract; ``QC_JUDGE_SPEC_ID`` names it in every QC record."""


def _spec_payload() -> dict:
    return {
        "model": QC_JUDGE.model,
        "revision": QC_REVISION,
        "sampling": asdict(QC_JUDGE.sampling),
        "prompt": QC_JUDGE.system_prompt,
        "max_completion_tokens": QC_JUDGE.max_completion_tokens,
        "reasoning_effort": QC_JUDGE.reasoning_effort,
    }


QC_JUDGE_SPEC_ID = (
    "judge-spec-"
    + hashlib.sha256(json.dumps(_spec_payload(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
)
"""The stable id a QC record stores for ``QC_JUDGE``."""


def judge_reference() -> dict:
    """The reviewer descriptor recorded beside the QC summary and rendered as a chip."""
    return {
        "spec_id": QC_JUDGE_SPEC_ID,
        "model": QC_MODEL,
        "revision": QC_REVISION,
        "endpoint": QC_ENDPOINT,
        "sampling": asdict(QC_JUDGE.sampling),
        "max_completion_tokens": QC_MAX_COMPLETION_TOKENS,
        "reasoning_effort": QC_REASONING_EFFORT,
        "prompt_sha256": hashlib.sha256(QC_PROMPT.encode()).hexdigest(),
    }
