# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evalchemy math prompts and source conversion."""

import json
from typing import Any

from verifyit.spec import JudgeSpec

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.importers.evalchemy.grader import source_package
from taskcompendium.importers.evalchemy.judge_prompts import EQUIVALENCE_JUDGE_TEMPLATE
from taskcompendium.importers.evalchemy.scorers.olympiad import reference_answers
from taskcompendium.importers.fewshot import Document, FewshotPolicy, FewshotSampling, GenerationTemplate, pinned_prompts
from taskcompendium.models import TaskSpec, TextMessage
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
    )
    return task.model_copy(update={"tags": ("eval", "source:evalchemy", "benchmark:AMC23")})


OLYMPIADBENCH_OE_TO_MATH_EN = "OE_TO_maths_en_COMP"
# OpenBMB/OlympiadBench's English open-ended prompt for multi-answer problems, from Evaluator.make_prompt in
# inference/code/evaluators/evaluator.py at ba5b26a7e2849940b598a9159c1190daa2b9175f.
OLYMPIADBENCH_MULTIPLE_ANSWER_INSTRUCTION = (
    "The problem has multiple answers. "
    'Please end your solution with "So the final answer is \\boxed{multiple answers connected with commas}."'
)


def convert_olympiad(row: RawRow, context: ConversionContext, *, judged: bool) -> TaskSpec:
    benchmark = "OlympiadBench" if judged else "OlympiadBenchDeterministic"
    return olympiad_task(
        row,
        context,
        problem=row.data["problem"],
        answers=reference_answers(row.data["answer"]),
        judged=judged,
        benchmark=benchmark,
    )


def is_olympiadbench_oe_to_math_en(row: dict[str, Any], _context: ConversionContext) -> bool:
    return row["source"] == OLYMPIADBENCH_OE_TO_MATH_EN


def convert_olympiadbench(row: RawRow, context: ConversionContext, *, benchmark: str) -> TaskSpec:
    """Render an OlympiadBench row with one joint reference per final answer, graded then judged.

    A multi-part answer lists every part in one string, such as ``$69$,$84$``; dropping the dollar
    delimiters keeps the parts together, so a reply must give all of them, and the prompt asks for
    them in one box as OlympiadBench's own prompt does.
    """
    instruction = OLYMPIADBENCH_MULTIPLE_ANSWER_INSTRUCTION if row.data["is_multiple_answer"] else None
    problem = "\n\n".join(part for part in (row.data["context"], row.data["question"], instruction) if part)
    answers = tuple(answer.replace("$", "").strip() for answer in row.data["final_answer"])
    return olympiad_task(row, context, problem=problem, answers=answers, judged=True, benchmark=benchmark)


def olympiad_task(
    row: RawRow,
    context: ConversionContext,
    *,
    problem: str,
    answers: tuple[str, ...],
    judged: bool,
    benchmark: str,
) -> TaskSpec:
    """Ask for a boxed answer, graded against any of ``answers`` and, when ``judged``, then by the equivalence judge."""
    judge = (
        JudgeSpec(
            references=(json.dumps(list(answers), ensure_ascii=False),),
            question=problem,
            rubric="labels",
            transport_attempts=1,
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
            max_completion_tokens=2048,
        )
        if judged
        else None
    )
    environment = required_grader_environment(context)
    if judged:
        environment = environment.model_copy(update={"capabilities": (*environment.capabilities, "network")})
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=MATH_PROMPT.format(problem=problem)),),
        package=source_package(
            "olympiad",
            {"expected": answers, "judged": judged},
            environment=environment,
            judge=judge,
            timeout=60 + judge.transport_budget if judge is not None else 60,
        ),
        evidence=dict(row.data),
    )
    return task.model_copy(update={"tags": ("eval", "source:evalchemy", f"benchmark:{benchmark}")})
