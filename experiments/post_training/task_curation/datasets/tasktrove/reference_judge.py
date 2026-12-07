# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove reference-judge tasks re-declared on the in-process verifyit reference rubric.

The archived conversion delivered each task's request as the prompt and graded the reply
against a standard answer with rewardkit inside an environment the BackendSurvey measured
as unresolvable (the unresolved Docker build context). The repair keeps the reply delivery
and re-declares the grader: the verifyit reference rubric exact-gates the archived
reference answer and passes the survivors to the judge, graded in process on the served
substitute judge (the source-judge-substitution ruling 2026-11-23). The source's judge
configuration, criteria and reference stay beside the grader for review.
"""

import json
from dataclasses import replace

from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.spec import RUBRIC_REFERENCE, EmptyOutputPolicy

from experiments.post_training.task_curation.datasets.tasktrove.judged import REWRITE_REASON
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import (
    DECLARED_AGGREGATION,
    response_instruction,
    substituted_judge_spec,
)

JUDGE_FILES = ("tests/judge.toml", "tests/reference.txt")
"""The archived verifier files a reference-judge repair re-declares on."""

EVIDENCE_FILES = ("tests/verifier_data.json", "tests/judge_prompt.md")
"""The archived grading context that rides beside the grader for review when present."""

REFERENCE_QUESTION = (
    "The candidate response is the assistant's reply to the request below; grade it " "against the standard answer."
)
"""The judge's framing: what the candidate is, never the solver's writing instructions."""


def reference_judge_task(
    task: TaskSpec, *, environment: EnvironmentRequirements | None = None
) -> TaskSpec | ImportRejection:
    """Re-declare an archived reference-judge task on the in-process verifyit reference rubric.

    The archived verifier package carries the judge configuration, the standard answer
    and the request; the prompt delivers to the response file. Returns an
    ``ImportRejection`` when the package lacks its judge files, the declared aggregation
    is not the source's own, or the prompt's delivery cannot be rewritten exactly.
    ``environment`` selects grading in a fresh machine that exports the judge endpoint;
    ``None`` grades in process.
    """
    files = {}
    for resource in task.resources.verifier:
        path = resource.path
        if path in JUDGE_FILES or path in EVIDENCE_FILES or path in ("metadata.json",):
            files[path] = resource_bytes(resource)
    if "tests/judge.toml" not in files or "tests/reference.txt" not in files:
        return unsupported("missing_judge_package", "The archived verifier package lacks the judge files")
    if "metadata.json" not in files:
        return unsupported("missing_metadata", "The archived package's metadata.json is required")
    try:
        aggregation = json.loads(files["metadata.json"]).get("aggregation")
    except json.JSONDecodeError:
        return source_defect("invalid_judge_package", "The archived judge files are not valid JSON")
    if aggregation != DECLARED_AGGREGATION:
        return unsupported(
            "undeclared_aggregation",
            f"The archive declares aggregation {aggregation!r}; the repair implements only "
            f"{DECLARED_AGGREGATION} and never averages criteria",
        )
    event = next((message for message in task.context.events if message.role == "user"), None)
    if event is None:
        return source_defect("missing_prompt", "The archived task's user prompt is required")
    rewritten = response_instruction(event.content)
    if "response.txt" in rewritten:
        return unsupported("unrewritten_delivery", "The prompt still delivers to the response file after the rewrite")
    spec = replace(
        substituted_judge_spec(),
        rubric=RUBRIC_REFERENCE,
        references=(files["tests/reference.txt"].decode(errors="replace"),),
        question=REFERENCE_QUESTION,
        # The grading controls require a judge-graded task's empty control to reach the
        # judge for a remote verdict: a local zero gate refuses the control.
        empty_output=EmptyOutputPolicy.GRADE,
        # The substitute judge reasons before its verdict; the inherited budget filled
        # with reasoning alone and the retry had no larger budget to fall back to.
        max_completion_tokens=16384,
        incomplete_retry_tokens=32768,
    )
    evidence_resources = [
        inline_resource("source/judge.toml", files["tests/judge.toml"]),
        inline_resource("source/reference.txt", files["tests/reference.txt"]),
    ]
    evidence_resources.extend(
        inline_resource(f"source/{path.rsplit('/', 1)[-1]}", files[path])
        for path in sorted(files)
        if path in EVIDENCE_FILES
    )
    package = verifyit_package(spec, tuple(evidence_resources), environment=environment)
    repaired = task.model_copy(
        update={
            "context": task.context.model_copy(update={"events": (TextMessage(role="user", content=rewritten),)}),
            "answer_type": AnswerType.TEXT,
            "answer_format": PlainText(),
            # The reply delivery needs no machine: the archived conversion's agent
            # environment (an unresolved Docker build context, the original exclusion's
            # cause) does not describe a conversation task.
            "environment_requirements": EnvironmentRequirements(),
            "grader": package.grader,
            "resources": ResourceGroups(verifier=package.resources),
            # The archived conversion tagged these tasks for the native Harbor census;
            # the repair re-declares them as judged verifyit tasks. This family grades
            # against its archived standard answer, so the rubric carries a reference.
            "tags": ("judge", "reference", "freeform"),
        }
    )
    return rewritten_task(repaired, original=event.content, reason=REWRITE_REASON)
