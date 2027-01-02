# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin the Atlas task-quality QC reviewer as a bound :class:`verifyit.spec.JudgeSpec`.

The Atlas QC stage asks one question per sampled task -- whether the visible prompt, resources and
verifier agree -- and records ``good``/``some_issues``/``bad``/``unknown`` with a cited explanation.
The rubric text is the taskcompendium assessment rubric; the reply contract is its strict
``assess_task`` tool schema. Binding that pair to a serving identity and request sampling yields a
content-addressed ``judge_spec_id``, so a QC receipt can store the reviewer identity instead of a
free-text model string.
"""

from dataclasses import replace

from taskcompendium.pipeline.assessment import TaskJudgment
from taskcompendium.pipeline.assessment_review import ASSESSMENT_RUBRIC, TOOL_NAME
from verifyit.spec import RUBRIC_LABELS, JudgeSamplingParams, JudgeSpec

from experiments.evaluation.judge_binding import judge_spec
from experiments.evaluation.judge_config import MICRO210_JUDGE, JudgeConfig

ATLAS_QC_RUBRIC_VERSION = "atlas-qc-stage/assessment-v2"

ATLAS_QC_TRUNCATION_RULE = (
    "\n\nEvidence-packet truncation rule: a truncation marker (such as '...[truncated middle]...') "
    "or an entry in `omissions` is an evidence-packet size limitation, NEVER a defect in the "
    "underlying task. If the target item or context required to verify answerability may lie "
    "inside an omitted span, you MUST return verdict='unknown' (never 'bad' or 'some_issues')."
)

ATLAS_QC_RUBRIC = f"{ASSESSMENT_RUBRIC}{ATLAS_QC_TRUNCATION_RULE}"
"""The QC system prompt: the assessment rubric plus the packet-truncation rule."""

ATLAS_QC_SAMPLING = JudgeSamplingParams(temperature=0.0, top_p=0.95)
"""QC review sampling: deterministic decoding at the judge's reference top_p."""

ATLAS_QC_MAX_COMPLETION_TOKENS = 4096
ATLAS_QC_PACKET_CHAR_LIMIT = 120_000
"""Evidence-packet prompt budget; longer prompts keep a prefix and suffix with a marked omission."""


def atlas_qc_judge(serving: JudgeConfig) -> JudgeSpec:
    """Bind the Atlas QC rubric to ``serving`` and return the content-addressed review spec."""
    rubric = JudgeSpec(
        rubric=RUBRIC_LABELS,
        system_prompt=ATLAS_QC_RUBRIC,
        response_format={"tool": TOOL_NAME, "parameters": TaskJudgment.model_json_schema()},
        verdict_patterns=("good", "some_issues", "bad", "unknown"),
        label_scores={"good": 1.0, "some_issues": 0.5, "bad": 0.0, "unknown": 0.0},
        sampling=ATLAS_QC_SAMPLING,
        max_completion_tokens=ATLAS_QC_MAX_COMPLETION_TOKENS,
        reasoning_effort="low",
        request_timeout=300.0,
        transport_attempts=4,
        transport_budget=1200.0,
    )
    return judge_spec(serving, rubric)


ATLAS_QC_TOGETHER_JUDGE = replace(MICRO210_JUDGE, token_budgets=(ATLAS_QC_MAX_COMPLETION_TOKENS,))
"""Together serverless GLM-5.3-Flash as the QC reviewer transport."""

ATLAS_QC_TOGETHER_SPEC = atlas_qc_judge(ATLAS_QC_TOGETHER_JUDGE)
"""The pinned Together GLM-5.3-Flash QC reviewer."""

ATLAS_QC_REASONING_EFFORT = "low"
"""The reasoning effort the pinned reviewer declares."""
