# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evalchemy math prompts and source conversion."""

import json

from verifyit.spec import JudgeSpec

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.importers.evalchemy.grader import source_package
from taskcompendium.importers.evalchemy.judge_prompts import EQUIVALENCE_JUDGE_TEMPLATE
from taskcompendium.importers.evalchemy.scorers.olympiad import reference_answers
from taskcompendium.importers.fewshot import Document, FewshotPolicy, FewshotSampling, GenerationTemplate, pinned_prompts
from taskcompendium.models import PlainText, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, RawRow

MATH_PROMPT = "Problem: {problem}\nMark your solution with \\boxed\nAnswer:"


def gsm8k_cot_prompt(doc: Document) -> str:
    return "Q: " + doc["question"] + "\nA:"


def gsm8k_cot_demonstration(doc: Document) -> str:
    return gsm8k_cot_prompt(doc) + " " + doc["target"] + "\n\n"


def gsm8k_cot_template() -> GenerationTemplate:
    return GenerationTemplate(
        "gsm8k_cot",
        gsm8k_cot_prompt,
        gsm8k_cot_demonstration,
        FewshotPolicy(8, FewshotSampling.FIRST, examples=tuple(pinned_prompts()["gsm8k_cot"])),
    )


def minerva_prompt(doc: Document) -> str:
    return "Problem:\n" + doc["problem"] + "\n\nSolution:"


def minerva_demonstration(doc: Document) -> str:
    return minerva_prompt(doc) + " " + doc["solution"] + "\n\n"


def minerva_template(subject: str = "") -> GenerationTemplate:
    return GenerationTemplate(
        "minerva_math",
        minerva_prompt,
        minerva_demonstration,
        FewshotPolicy(4, FewshotSampling.FIRST, examples=tuple(pinned_prompts()["minerva_math"])),
        subject=subject,
    )


def boxed_math_task(
    row: RawRow,
    context: ConversionContext,
    *,
    answer_field: str,
    benchmark: str,
) -> TaskSpec | ImportRejection:
    """Render an exact source prompt and retain the boxed-math grading protocol."""
    answer = row.data.get(answer_field)
    if answer is None or not str(answer).strip():
        return source_defect("missing_reference", f"The source requires {answer_field}")
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=MATH_PROMPT.format_map(row.data)),),
        package=source_package(
            "boxed_math", {"expected": str(answer)}, environment=required_grader_environment(context)
        ),
        evidence=dict(row.data),
        answer_format=PlainText(),
    )
    return task.model_copy(update={"tags": ("eval", "source:evalchemy", f"benchmark:{benchmark}")})


def convert_amc(row: RawRow, context: ConversionContext) -> TaskSpec:
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=MATH_PROMPT.format(problem=row.data["question"])),),
        package=source_package(
            "amc", {"expected": str(row.data["answer"])}, environment=required_grader_environment(context)
        ),
        evidence=dict(row.data),
        answer_format=PlainText(),
    )
    return task.model_copy(update={"tags": ("eval", "source:evalchemy", "benchmark:AMC23")})


OLYMPIAD_JUDGE_MAX_COMPLETION_TOKENS = 32768
OLYMPIAD_JUDGE_REQUEST_TIMEOUT = 300.0


def convert_olympiad(row: RawRow, context: ConversionContext, *, judged: bool) -> TaskSpec:
    answers = reference_answers(row.data["answer"])
    judge = (
        JudgeSpec(
            references=(json.dumps(list(answers), ensure_ascii=False),),
            question=row.data["problem"],
            rubric="labels",
            request_timeout=OLYMPIAD_JUDGE_REQUEST_TIMEOUT,
            transport_attempts=1,
            transport_budget=OLYMPIAD_JUDGE_REQUEST_TIMEOUT,
            parse_attempts=1,
            exact_gate=False,
            prompt_template=EQUIVALENCE_JUDGE_TEMPLATE.replace("{reference_answers}", "{reference}").replace(
                "{candidate_answer}", "{candidate}"
            ),
            label_scores={"correct": 1.0, "incorrect": 0.0, "not_attempted": 0.0},
            label_metrics={
                label: {
                    "accuracy": float(label == "correct"),
                    "incorrect": float(label == "incorrect"),
                    "not_attempted": float(label == "not_attempted"),
                    "judge_failed": 0.0,
                }
                for label in ("correct", "incorrect", "not_attempted")
            },
            label_scan="whole",
            label_case="upper",
            max_completion_tokens=OLYMPIAD_JUDGE_MAX_COMPLETION_TOKENS,
        )
        if judged
        else None
    )
    environment = required_grader_environment(context)
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=MATH_PROMPT.format(problem=row.data["problem"])),),
        package=source_package(
            "olympiad",
            {"expected": answers, "judged": judged},
            environment=environment,
            judge=judge,
            timeout=60 + judge.transport_budget if judge is not None else 60,
        ),
        evidence=dict(row.data),
        answer_format=PlainText(),
    )
    benchmark = "OlympiadBench" if judged else "OlympiadBenchDeterministic"
    return task.model_copy(update={"tags": ("eval", "source:evalchemy", f"benchmark:{benchmark}")})
