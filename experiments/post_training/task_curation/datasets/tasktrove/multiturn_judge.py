# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove multiturn judge tasks re-declared on the in-process verifyit checklist rubric.

The archived conversion delivered each multiturn transcript as the prompt and graded the final
reply with rewardkit inside an environment the BackendSurvey measured as unresolvable (the
unresolved Docker build context). The repair keeps the reply delivery and re-declares the
grader: the verifyit checklist rubric asks one yes/no question per semantic criterion with the
transcript as the judge's context file, graded in process on the served substitute judge (the
source-judge-substitution ruling 2026-11-23). The source's judge configuration, criteria and
transcript stay beside the grader for review.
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
from verifyit.spec import RUBRIC_CHECKLIST, EmptyOutputPolicy

from experiments.post_training.task_curation.datasets.tasktrove.judged import (
    REWRITE_REASON,
    response_instruction,
    substituted_judge_spec,
)

CONVERSATION_CONTEXT = "conversation.txt"
"""The transcript resource the packaged checklist judge reads as its context file."""

CHECKLIST_QUESTION = (
    "The conversation above ends with a user request. The candidate response is the "
    "assistant's final reply to that request; grade the requirement against that reply."
)
"""The judge's framing: what the candidate is, never the solver's writing instructions."""

JUDGE_FILES = ("tests/judge.toml", "tests/semantic_criteria.json")
"""The archived verifier files a multiturn judge repair re-declares on."""

CONTEXT_CHAR_LIMIT = 150_000
"""The judge's transcript budget; the archive's longest transcript has 142,554 characters."""

DECLARED_AGGREGATION = "all_criteria_must_pass"
"""The only rubric aggregation the repair implements: every criterion must hold.

The task spec is the data — a mean-of-criteria default would change it, so an
archive declaring anything else (or nothing) is an error, never averaged.
"""


def multiturn_checklist_task(
    task: TaskSpec, *, environment: EnvironmentRequirements | None = None
) -> TaskSpec | ImportRejection:
    """Re-declare an archived multiturn judge task on the in-process verifyit checklist rubric.

    The archived verifier package carries the judge configuration, the semantic criteria and
    the multiturn transcript; the prompt embeds the transcript and delivers to the response
    file. Returns an ``ImportRejection`` when the archive grades through a deterministic gate,
    the package lacks its judge files, the criteria are not YES/NO questions over a nonempty
    transcript that fits the judge's context, every criterion expects NO, or the prompt's
    delivery or embedded transcript cannot be rewritten exactly. ``environment`` selects
    grading in a fresh machine that exports the judge endpoint; ``None`` grades in process.
    """
    verifier_paths = {resource.path for resource in task.resources.verifier}
    if "tests/deterministic_criteria.json" in verifier_paths:
        # The archive's test.sh runs tests/deterministic_gate before the judge and scores a
        # failed gate 0. The gate's criteria are not among the semantic criteria the judge
        # sees, so a gated row stays out of this repair with this record.
        return source_defect(
            "deterministic_variant",
            "The archive grades through the deterministic gate (tests/deterministic_criteria.json + "
            "tests/deterministic_gate), which the multiturn judge repair does not run",
        )
    files = {}
    for resource in task.resources.verifier:
        path = resource.path
        if path in JUDGE_FILES or path in ("metadata.json",) or path.endswith("verifier_data.json"):
            files[path] = resource_bytes(resource)
    verifier_path = next((path for path in files if path.endswith("verifier_data.json")), None)
    if "tests/judge.toml" not in files or verifier_path is None or "tests/semantic_criteria.json" not in files:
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
    try:
        data = json.loads(files[verifier_path])
        criteria_doc = json.loads(files["tests/semantic_criteria.json"])
    except json.JSONDecodeError:
        return source_defect("invalid_judge_package", "The archived judge files are not valid JSON")
    conversation = data.get("conversation")
    if not isinstance(conversation, str) or not conversation.strip():
        return source_defect("missing_conversation", "The multiturn transcript is required")
    if len(conversation) > CONTEXT_CHAR_LIMIT:
        return unsupported(
            "transcript_over_context_limit",
            f"The transcript has {len(conversation)} characters; the judge reads at most {CONTEXT_CHAR_LIMIT}",
        )
    requirements = tuple(
        (entry["question"], entry["expected"])
        for entry in criteria_doc
        if isinstance(entry, dict)
        and isinstance(entry.get("question"), str)
        and entry.get("question").strip()
        and entry.get("expected") in ("YES", "NO")
    )
    if not requirements or len(requirements) != len(criteria_doc):
        return unsupported("invalid_criteria", "Every semantic criterion needs a question and a YES/NO expected verdict")
    if all(expected == "NO" for _, expected in requirements):
        return source_defect(
            "no_positive_criterion",
            "Every semantic criterion expects NO, so the rubric mostly checks for mistakes an empty reply cannot make",
        )
    # The source's declared aggregation is all_criteria_must_pass: the judge grades ONE
    # holistic requirement — every criterion must hold — so a vacuous pass on a negative
    # criterion can never outweigh a failed positive one.
    conjunction = "\n".join(
        f"{index}. {question} Required verdict: {expected}."
        for index, (question, expected) in enumerate(requirements, 1)
    )
    criteria = (
        "The response satisfies EVERY requirement below; the source's rubric aggregates "
        f"{DECLARED_AGGREGATION}, so the score is 1 only when all of them hold:\n{conjunction}",
    )
    event = next((message for message in task.context.events if message.role == "user"), None)
    if event is None:
        return source_defect("missing_prompt", "The archived task's user prompt is required")
    rewritten = response_instruction(event.content)
    if "response.txt" in rewritten:
        return unsupported("unrewritten_delivery", "The prompt still delivers to the response file after the rewrite")
    if conversation not in rewritten:
        return unsupported("unembedded_conversation", "The prompt does not embed the transcript verbatim")
    spec = replace(
        substituted_judge_spec(),
        rubric=RUBRIC_CHECKLIST,
        criteria=criteria,
        question=CHECKLIST_QUESTION,
        context=CONVERSATION_CONTEXT,
        context_char_limit=CONTEXT_CHAR_LIMIT,
        # The grading controls require a judge-graded task's empty control to reach the
        # judge for a remote verdict: a local zero gate refuses the control.
        empty_output=EmptyOutputPolicy.GRADE,
        # The substitute judge reasons over the full transcript before its verdict; the
        # inherited 2048-token budget filled with reasoning alone and the retry had no
        # larger budget to fall back to.
        max_completion_tokens=16384,
        incomplete_retry_tokens=32768,
    )
    package = verifyit_package(
        spec,
        (
            inline_resource("source/judge.toml", files["tests/judge.toml"]),
            inline_resource("source/verifier_data.json", files[verifier_path]),
            inline_resource("source/semantic_criteria.json", files["tests/semantic_criteria.json"]),
            inline_resource(CONVERSATION_CONTEXT, conversation.encode()),
        ),
        environment=environment,
    )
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
            # the repair re-declares them as judged verifyit tasks.
            "tags": ("judge", "rubric", "no-reference", "freeform"),
        }
    )
    return rewritten_task(repaired, original=event.content, reason=REWRITE_REASON)
