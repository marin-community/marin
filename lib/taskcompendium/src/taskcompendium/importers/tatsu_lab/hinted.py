# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hinted few-shot completion prompts for GSM8K and OlympiadBench (Hinted Scaling Laws, arXiv 2611.02270).

The hint construction, its placement and the answer redaction follow the paper's released code,
tatsu-lab/hinted-scaling-laws at ``c0490e53ba8eae58bf5375f6b56956f0d57dad30``
(``src/hinted/benchmarks/__init__.py``, ``src/hinted/benchmarks/gsm8k_delphi.py`` and
``src/hinted/runner/__init__.py``):

- H = 0 is the plain few-shot prompt, unchanged.
- H > 0 uses the hint-block format: every exemplar shows its own reference solution degraded at the
  target's level on a ``Hint:`` line, followed by its complete solution; the target ends with its
  degraded hint and the answer prefix, so the model writes a complete solution and the scorer sees
  only that completion.
- Truncation keeps the first ``ceil(H * words)`` whitespace-delimited words and then replaces
  standalone occurrences of the final answer with ``<mask>``. Masking keeps a seeded random
  ``ceil(H * words)`` words, replaces the others with ``<mask>`` and does not redact the answer.

The paper evaluates GSM8K only. OlympiadBench uses the hint-block format with the Minerva four-shot
prompt. The MATH demonstrations' references stop before their boxed answers. Each OlympiadBench
target, whose solutions have no box, uses its whole first solution with the answer masked wherever it
appears, matched across whitespace and ``$``, before either hint method degrades it.
"""

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from verifyit.grade import VERDICT_JSON
from verifyit.spec import EmptyOutputPolicy

from taskcompendium.convert.answers import source_evidence
from taskcompendium.convert.script_grader import GRADE_ARGV, grade_script
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.evaluation.spec import EvaluationItem
from taskcompendium.grader import GraderPackage
from taskcompendium.importers.evalchemy.grader import scorer_revision, source_package
from taskcompendium.importers.evalchemy.math import minerva_demonstration, minerva_prompt
from taskcompendium.importers.evaluation_harness import (
    HarnessTemplate,
    compile_generation_documents,
    generation_item,
)
from taskcompendium.importers.fewshot import Document, parquet_documents, pinned_prompts
from taskcompendium.models import (
    FileReward,
    GraderMachine,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource, resource_bytes

HINTED_SCALING_LAWS_REVISION = "c0490e53ba8eae58bf5375f6b56956f0d57dad30"
HINT_LEVELS = tuple(round(0.1 * step, 1) for step in range(1, 11))
REDACTION = "<mask>"
GSM8K_HINTED_POPULATION = 256
GSM8K_SHOTS = 5
_GSM8K_GRADER_FILES = grade_script(Path(__file__).with_name("gsm8k_grader.py"))
GSM8K_SCORER_REVISION = hashlib.sha256(resource_bytes(_GSM8K_GRADER_FILES[0])).hexdigest()[:16]
MINERVA_SHOTS = 4
MINERVA_PROFILE = "minerva_math"
MINERVA_SCORER = "minerva_math_verify"
MINERVA_SCORER_REVISION = scorer_revision(MINERVA_SCORER)
_WORD = re.compile(r"\S+")
_NUMERIC_ANSWER = re.compile(r"-?\$?[\d,]*\.?\d+")
_INTEGER = re.compile(r"-?\d+")
_GROUPED = re.compile(r"-?\d{1,3}(?:,\d{3})+")
_FINAL_ANSWER_LINE = "\nFinal Answer:"


class HintMethod(StrEnum):
    NONE = "none"
    TRUNCATION = "truncation"
    MASKING = "masking"


def _stable_int(*parts: object) -> int:
    text = "||".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _kept_words(words: Sequence[re.Match[str]], fraction: float) -> int:
    return max(0, min(len(words), math.ceil(len(words) * fraction)))


def mask_words(text: str, fraction: float, *, seed: str) -> str:
    """Keep ``ceil(fraction * words)`` words chosen by a hash of (seed, fraction), masking the rest.

    Whitespace is preserved. Masks at different fractions are independent draws, not nested.
    """
    words = list(_WORD.finditer(text))
    keep = _kept_words(words, fraction)
    visible = set(range(len(words)))
    if len(words) > keep:
        rng = random.Random(_stable_int(seed, "mask_word", fraction))
        visible -= set(rng.sample(range(len(words)), len(words) - keep))
    parts = []
    cursor = 0
    for index, word in enumerate(words):
        parts.append(text[cursor : word.start()])
        parts.append(word.group(0) if index in visible else REDACTION)
        cursor = word.end()
    parts.append(text[cursor:])
    return "".join(parts)


def truncate_words(text: str, fraction: float) -> str:
    """Keep the first ``ceil(fraction * words)`` words, with all whitespace when keeping every word."""
    words = list(_WORD.finditer(text))
    keep = _kept_words(words, fraction)
    if keep == 0:
        return ""
    if keep == len(words):
        return text
    return text[: words[keep - 1].end()]


def _grouped_digits(digits: str) -> str:
    groups = []
    while len(digits) > 3:
        digits, tail = digits[:-3], digits[-3:]
        groups.insert(0, tail)
    return ",".join([digits, *groups])


def _answer_variants(answer: str) -> set[str]:
    """Numeric answers have their plain and comma-grouped spellings; others, such as LaTeX, have one."""
    stripped = answer.strip()
    if not _NUMERIC_ANSWER.fullmatch(stripped):
        return {stripped}
    plain = stripped.replace(",", "").replace("$", "")
    variants = {plain}
    sign, digits = (plain[0], plain[1:]) if plain.startswith("-") else ("", plain)
    if digits.isdigit() and len(digits) > 3:
        variants.add(sign + _grouped_digits(digits))
    return variants


def _answer_pattern(answer: str) -> str:
    return "|".join(re.escape(variant) for variant in sorted(_answer_variants(answer), key=len, reverse=True))


def _spacing_tolerant(text: str) -> str:
    """A pattern for ``text`` that also matches it with whitespace or ``$`` between its characters."""
    return r"[\s$]*".join(re.escape(char) for char in text if not char.isspace() and char != "$")


def redact_answer(text: str, answer: str) -> str:
    """Replace standalone occurrences of the final answer with ``<mask>``, as the paper does.

    An answer never matches inside a longer number (18 does not match 180 or 1.18). Like the paper's
    guard, this also spares an answer followed by a period, such as a sentence-final "18.".
    """
    return re.sub(rf"(?<![\d.])(?:{_answer_pattern(answer)})(?![\d.])", REDACTION, text)


def redact_math_answer(text: str, answer: str) -> str:
    """Like ``redact_answer``, but also masks an answer followed by a period that does not start a decimal.

    The answer matches with any whitespace or ``$`` between its characters, so ``2n-2`` also masks
    ``$2 n-2$`` and ``19133`` masks the digits of ``\\mathbf{1 9 1 3 3}``. A list of integers such as
    ``1,3,5`` masks each element. A comma-grouped number such as ``2,125``, where every group after the
    first has three digits, stays one number.
    """
    stripped = answer.strip()
    parts = [part.strip() for part in stripped.split(",")]
    if len(parts) > 1 and all(_INTEGER.fullmatch(part) for part in parts) and not _GROUPED.fullmatch(stripped):
        variants = set(parts)
    else:
        variants = _answer_variants(answer)
    patterns = sorted((_spacing_tolerant(variant) for variant in variants), key=len, reverse=True)
    return re.sub(rf"(?<![\d.])(?:{'|'.join(patterns)})(?!\d|\.\d)", REDACTION, text)


Redact = Callable[[str, str], str]


def hint_text(reference: str, answer: str, method: HintMethod, level: float, *, seed: str, redact: Redact) -> str:
    """The degraded reference shown on a ``Hint:`` line; truncation hints pass through ``redact``."""
    if method is HintMethod.MASKING:
        return mask_words(reference, level, seed=seed)
    if method is HintMethod.TRUNCATION:
        return redact(truncate_words(reference, level), answer)
    raise ValueError(f"H > 0 requires a hint method, got {method}")


@dataclass(frozen=True)
class HintedExample:
    """One problem with the reference solution its hints are cut from."""

    problem_id: str
    question: str
    reference: str
    answer: str
    solution: str


def hint_block_prompt(
    target: HintedExample,
    exemplars: Sequence[HintedExample],
    method: HintMethod,
    level: float,
    *,
    render: Callable[[str, str, str | None], str],
    redact: Redact,
) -> tuple[str, str]:
    """Return the hinted prompt and the target's hint text.

    ``render(question, hint, solution)`` formats one block; the target's block has no solution.
    Exemplar masks use the paper's seeds ``<problem>|exemplar|<index>``, the target's ``<problem>|0``.
    """
    blocks = [
        render(
            exemplar.question,
            hint_text(
                exemplar.reference,
                exemplar.answer,
                method,
                level,
                seed=f"{target.problem_id}|exemplar|{index}",
                redact=redact,
            ),
            exemplar.solution,
        )
        for index, exemplar in enumerate(exemplars)
    ]
    shown = hint_text(target.reference, target.answer, method, level, seed=f"{target.problem_id}|0", redact=redact)
    return "".join(blocks) + render(target.question, shown, None), shown


def hinted_rows(
    base: Mapping[str, Any],
    target: HintedExample,
    exemplars: Sequence[HintedExample],
    method: HintMethod,
    *,
    render: Callable[[str, str, str | None], str],
    redact: Redact,
) -> Iterator[dict[str, Any]]:
    for level in HINT_LEVELS:
        prompt, shown = hint_block_prompt(target, exemplars, method, level, render=render, redact=redact)
        yield {**base, "prompt": prompt, "hint_method": method.value, "hint_level": level, "hint_text": shown}


def convert_hinted_gsm8k(row: RawRow, context: ConversionContext, *, benchmark: str) -> TaskSpec:
    """Package the paper's GSM8K scorer with one raw completion prompt."""
    grader = ScriptGrader(
        argv=GRADE_ARGV,
        cwd="/",
        placement=GraderMachine(environment=required_grader_environment(context)),
        empty_output=EmptyOutputPolicy.GRADE,
        timeout=60,
        reward=FileReward(files=(RewardFile(path=f"/app/{VERDICT_JSON}", format=RewardFileFormat.VERDICT_JSON),)),
    )
    config = inline_resource("config.json", json.dumps(row.data["grading"], allow_nan=False, sort_keys=True).encode())
    return convert_hinted(row, package=GraderPackage(grader, (*_GSM8K_GRADER_FILES, config)), benchmark=benchmark)


def convert_hinted_minerva(row: RawRow, context: ConversionContext, *, benchmark: str) -> TaskSpec:
    """Package the math-verify Minerva scorer with one raw completion prompt."""
    package = source_package(MINERVA_SCORER, row.data["grading"], environment=required_grader_environment(context))
    return convert_hinted(row, package=package, benchmark=benchmark)


def convert_hinted(row: RawRow, *, package: GraderPackage, benchmark: str) -> TaskSpec:
    """Keep a raw completion prompt and its source evidence together."""
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=row.data["prompt"]),),
        package=package,
        evidence=row.data,
    )
    return task.model_copy(
        update={"tags": ("eval", "source:hinted-scaling-laws", f"benchmark:{benchmark}", "checkpoint")}
    )


def hinted_item(task: TaskSpec) -> EvaluationItem:
    """A completion item grouped by hint method and level, so the reducer reports each H."""
    evidence = source_evidence(task)
    groups = {"hint_method": evidence["hint_method"], "hint_level": f"{evidence['hint_level']:.1f}"}
    return generation_item(task).model_copy(update={"groups": groups})


# GSM8K: the first 256 test problems in lm-eval's five-shot format (Question/Answer, seed-1234 exemplars).


def gsm8k_final_answer(document: Document) -> str:
    """The comma- and dollar-free answer the paper redacts and grades against."""
    return document["answer"].rsplit("#### ", 1)[1].strip().replace(",", "").replace("$", "")


def gsm8k_reference(document: Document) -> str:
    """The rationale without its ``#### N`` line; calculator annotations are kept, as in the paper."""
    rationale, separator, _ = document["answer"].rpartition("\n#### ")
    if not separator:
        raise ValueError("GSM8K answer lacks its '#### N' line")
    return rationale


def gsm8k_example(document: Document, problem_id: str) -> HintedExample:
    return HintedExample(
        problem_id=problem_id,
        question=document["question"],
        reference=gsm8k_reference(document),
        answer=gsm8k_final_answer(document),
        solution=document["answer"],
    )


def gsm8k_block(question: str, hint: str, solution: str | None) -> str:
    if solution is None:
        return f"Question: {question}\nHint: {hint}\nAnswer:"
    return f"Question: {question}\nHint: {hint}\nAnswer: {solution}\n\n"


def gsm8k_rows(
    documents: Sequence[dict[str, Any]],
    pool: Sequence[dict[str, Any]],
    method: HintMethod,
    *,
    source_row_prefix: str,
) -> Iterator[dict[str, Any]]:
    """Yield the plain prompt (``HintMethod.NONE``) or ten hinted prompts per problem."""
    template = HarnessTemplate(name="gsm8k", num_fewshot=GSM8K_SHOTS)
    plain = compile_generation_documents(documents[:GSM8K_HINTED_POPULATION], pool, template)
    for ordinal, row in enumerate(plain):
        document = row["document"]
        problem_id = str(ordinal)
        base = {
            "document": document,
            "profile": "gsm8k",
            "num_fewshot": GSM8K_SHOTS,
            "fewshot_indices": row["fewshot_indices"],
            "fewshot_seed": row["fewshot_seed"],
            "problem_id": problem_id,
            "reference_id": f"{source_row_prefix}:{ordinal}",
            "reference": gsm8k_reference(document),
            "grading": {"expected": gsm8k_final_answer(document)},
            "hinted_scaling_laws_revision": HINTED_SCALING_LAWS_REVISION,
        }
        if method is HintMethod.NONE:
            yield {**base, "prompt": row["prompt"], "hint_method": method.value, "hint_level": 0.0, "hint_text": ""}
            continue
        exemplars = [gsm8k_example(pool[index], f"train:{index}") for index in row["fewshot_indices"]]
        yield from hinted_rows(
            base, gsm8k_example(document, problem_id), exemplars, method, render=gsm8k_block, redact=redact_answer
        )


def read_hinted_gsm8k(
    path: StoragePath, context: ConversionContext, *, method: HintMethod, pool_file: str, source_row_prefix: str
) -> Iterator[dict[str, Any]]:
    documents = list(parquet_documents(path))
    pool = list(parquet_documents(context.inputs["fewshot"] / pool_file))
    yield from gsm8k_rows(documents, pool, method, source_row_prefix=source_row_prefix)


# The Minerva four-shot format. The pinned demonstrations are MATH problems, so their references cut each
# solution before its boxed answer.

_BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")
_DOLLARS = re.compile(r"(?<!\\)\$\$|(?<!\\)\$")
_OPEN_DISPLAY = re.compile(r"\\\[|\\\(|\\begin\{[^}]*\}")
# What a cut before the box can leave dangling: a relation, an alignment marker, a line break or a bare opener.
_DANGLING_TAIL = re.compile(r"(?:&?\s*=|&|\\\\|(?<!\\)\$\$|(?<!\\)\$|\\\[|\\\(|\\begin\{[^}]*\})\s*$")


def _unclosed_closers(text: str) -> list[str]:
    """Closers for the math left open in ``text``, innermost (latest opened) first."""
    unclosed: list[tuple[int, str]] = []
    open_delimiter: re.Match[str] | None = None
    for match in _DOLLARS.finditer(text):
        if open_delimiter is None:
            open_delimiter = match
        elif match.group(0) == open_delimiter.group(0):
            open_delimiter = None
    if open_delimiter is not None:
        unclosed.append((open_delimiter.start(), open_delimiter.group(0)))
    for match in _OPEN_DISPLAY.finditer(text):
        opener = match.group(0)
        closer = {"\\[": "\\]", "\\(": "\\)"}.get(opener, opener.replace("\\begin", "\\end"))
        if closer not in text[match.end() :]:
            unclosed.append((match.start(), closer))
    return [closer for _, closer in sorted(unclosed, reverse=True)]


def math_reference(solution: str) -> str:
    """Cut the solution before its first ``\\boxed{}`` answer and close the math the cut leaves open.

    Cutting at the first box also removes alternative solutions and alternative answer forms that
    follow it. A dangling relation, alignment marker or empty opener before the box is trimmed, and
    every still-open delimiter or environment is closed, so a derivation written as one math block
    keeps its steps.
    """
    box = _BOXED.search(solution)
    if box is None:
        raise ValueError("MATH solution lacks a boxed answer")
    head = solution[: box.start()].rstrip()
    while (trimmed := _DANGLING_TAIL.sub("", head).rstrip()) != head:
        head = trimmed
    return head + "".join(closer if closer.startswith("$") else f" {closer}" for closer in _unclosed_closers(head))


def minerva_example(document: Document, problem_id: str, answer: str) -> HintedExample:
    worked = document["solution"].split(_FINAL_ANSWER_LINE, 1)[0]
    return HintedExample(
        problem_id=problem_id,
        question=document["problem"],
        reference=math_reference(worked),
        answer=answer,
        solution=document["solution"],
    )


def minerva_block(problem: str, hint: str, solution: str | None) -> str:
    if solution is None:
        return f"Problem:\n{problem}\n\nHint: {hint}\n\nSolution:"
    return f"Problem:\n{problem}\n\nHint: {hint}\n\nSolution: {solution}\n\n"


def minerva_plain_prompt(document: Document, exemplars: Sequence[Document]) -> str:
    return "".join(minerva_demonstration(example) for example in exemplars) + minerva_prompt(document)


def minerva_exemplars() -> list[HintedExample]:
    """The four pinned Minerva demonstrations, answered by their 'Final Answer' line."""
    examples = []
    for index, example in enumerate(pinned_prompts()[MINERVA_PROFILE]):
        final = example["solution"].rsplit("The final answer is ", 1)[1].split(". I hope it is correct.")[0]
        examples.append(minerva_example(example, f"minerva:{index}", final.strip().strip("$")))
    return examples


def _minerva_rows(
    document: Document,
    target: HintedExample,
    grading: Mapping[str, Any],
    method: HintMethod,
    *,
    source_row_prefix: str,
) -> Iterator[dict[str, Any]]:
    """Yield the four-shot Minerva prompts for one problem: the plain prompt at H=0, else one per hint level."""
    base = {
        "document": document,
        "profile": MINERVA_PROFILE,
        "subject": document["subject"],
        "num_fewshot": MINERVA_SHOTS,
        "problem_id": target.problem_id,
        "reference_id": f"{source_row_prefix}:{target.problem_id}",
        "reference": target.reference,
        "grading": grading,
        "hinted_scaling_laws_revision": HINTED_SCALING_LAWS_REVISION,
    }
    if method is HintMethod.NONE:
        prompt = minerva_plain_prompt(document, pinned_prompts()[MINERVA_PROFILE])
        yield {**base, "prompt": prompt, "hint_method": method.value, "hint_level": 0.0, "hint_text": ""}
        return
    yield from hinted_rows(base, target, minerva_exemplars(), method, render=minerva_block, redact=redact_math_answer)


# OlympiadBench (text-only English competition math) in the Minerva four-shot format.

_BLANK_RUN = re.compile(r"\n{3,}")


def olympiad_document(row: Mapping[str, Any]) -> dict[str, Any]:
    """One OlympiadBench row as a Minerva document: its first worked solution and its final answer.

    The answer drops the LaTeX ``$`` delimiters and a trailing period.
    """
    answer = row["final_answer"][0].replace("$", "").strip().rstrip(".").strip()
    return {
        "problem": row["question"],
        "solution": _BLANK_RUN.sub("\n\n", row["solution"][0]).strip(),
        "answer": answer,
        "unique_id": str(row["id"]),
        "subject": row["subfield"],
    }


def olympiad_rows(
    documents: Sequence[dict[str, Any]],
    method: HintMethod,
    *,
    max_reference_chars: int,
    source_row_prefix: str,
) -> Iterator[dict[str, Any]]:
    """Yield four-shot Minerva prompts for OlympiadBench, skipping problems whose solution exceeds the cap.

    OlympiadBench solutions have no boxed answer to cut before and often state the answer first, so the
    reference is the whole first solution with every match of the answer masked before either hint
    method degrades it.
    """
    for document in documents:
        if len(document["solution"]) > max_reference_chars:
            continue
        target = HintedExample(
            problem_id=document["unique_id"],
            question=document["problem"],
            reference=redact_math_answer(document["solution"], document["answer"]),
            answer=document["answer"],
            solution=document["solution"],
        )
        # The Minerva scorer reads the boxed answer as the reference.
        grading = {"document": {"solution": f"$\\boxed{{{document['answer']}}}$"}}
        yield from _minerva_rows(document, target, grading, method, source_row_prefix=source_row_prefix)


def read_hinted_olympiad(
    path: StoragePath,
    context: ConversionContext,
    *,
    method: HintMethod,
    max_reference_chars: int,
    source_row_prefix: str,
) -> Iterator[dict[str, Any]]:
    documents = [olympiad_document(row) for row in parquet_documents(path)]
    yield from olympiad_rows(
        documents, method, max_reference_chars=max_reference_chars, source_row_prefix=source_row_prefix
    )
