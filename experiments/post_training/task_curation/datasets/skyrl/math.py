# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL math and numeric-answer sources, graded in process by verifyit.

Symbolic answers use the verifyit math comparator and need a golden control; integer
and numeric answers use the numeric comparator, which the structural checks already exercise.
"""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import (
    BOXED_ANSWER_FORMAT,
    PROOF_DEMAND,
    math_answer_task,
    numeric_answer_task,
    source_defect,
    unsupported,
)
from taskcompendium.models import ConversationInput, PlainText, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, Converter, ImportRejection, IntendedUse, RawRow
from verifyit.modes.extract import extract_boxed

from experiments.post_training.task_curation.datasets.skyrl import hardmath
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

MATH_CONTROLS = Controls(golden=reference_reply)
SOLUTION_FIELDS = ("solution", "answer_type", "extracted_answer", "source")
ASDIV_REVISION = "883f90a9a65bf00304ba8f37423910fe743abc47"
NUMINA_INEQUALITY = re.compile(r"[<>≤≥]|\\(?:leqslant|geqslant|leq|geq|le|ge|lt|gt)\b")
ASDIV_UNITS = re.compile(r"\s*\([^)]*\)\s*$")
HARDMATH_SYMBOLIC_SOURCE = "poly1_train"
HARDMATH_SYMBOLIC_TYPE = "nondimensionalization_symbolic"
HARDMATH_SYMBOLIC_COEFFICIENTS = ("a_1", "a_2", "a_3")
HARDMATH_POSITIVE_PREMISE = "Assume $a_1$, $a_2$, and $a_3$ are positive."
HARDMATH_DROP_DETAILS = {
    "integral_small_epsilon_limit_is_constant": (
        "The small-epsilon limit is the finite constant int_0^L dx/P(x), not a power of epsilon, so the "
        "requested regime formula does not exist"
    ),
    "laplace_reference_not_derivable": (
        "The Laplace-method maximum of the transcendental exponent has no closed form, so the shipped fit "
        "cannot be replaced by an exact leading term"
    ),
    "integral_reference_not_derivable": "The integral's leading terms cannot be derived from the printed prompt",
    "ode_large_x_reference_not_derivable": (
        "The large-x expression crosses the ODE's singularities with no continuation condition, and the "
        "shipped pair joins unrelated fits"
    ),
    "nondimensionalization_target_exponent_mismatch": (
        "The target form's exponents do not match the printed polynomial's exponents, so no scaling exists"
    ),
    "nondimensionalization_reference_not_derivable": "The nondimensionalization scale is not real and nonzero",
    "nondimensionalization_reference_disagrees": (
        "The derived epsilon does not reproduce the shipped value at the source's own precision"
    ),
    "polynomial_roots_reference_not_derivable": "The polynomial is outside the eps*x^p + s2*x^q + s3 family",
    "duplicate_reference_members": "The reference repeats a list member, which the list grader cannot satisfy",
    "unsupported_question_type": "The row's question_type is outside the repaired HARDMath families",
}
HARDMATH_UNSUPPORTED_REASONS = frozenset({"unsupported_question_type"})


REFERENCE_CHECK = (
    "Check that the reference answer solves the complete public problem. Difficulty alone is not a quality defect."
)

AIME24_RUBRIC = """
Preserve LaTeX, domains, quantifiers, and geometric assumptions. Do not demand decimal reformulation.

The source expects one integer from 0 through 999; leading zeros do not change the integer.

Check whether the premises specify a unique answer. Difficulty alone is not a quality defect.
"""

AIME_1983_2024_RUBRIC = f"""
Historical AIME answers are integers; contest year and problem number are kept as reference evidence. Reserve this
benchmark for evaluation.

{REFERENCE_CHECK}
"""

ASDIV_RUBRIC = f"""
The Body and Question jointly specify the problem. Answer parentheses contain units, which must agree with the public
quantity.

{REFERENCE_CHECK}
"""

DAPO_MATH_RUBRIC = f"""
Preserve every prompt message and the reward_model ground truth.

{REFERENCE_CHECK}
"""

DEEPSCALER_RUBRIC = """
Check the problem and reference answer for a unique mathematical result; preserve domains, LaTeX, and units.

The answer field is the key. A solution ending with an option letter does not override a numeric answer; compare the
actual arithmetic before alleging a contradiction.

This training blend includes historical AIME/AMC, Omni-MATH, and Still problems. Retain provenance and do not treat it
as uncontaminated evaluation data.

Difficulty and inability to solve immediately are not defects.
"""

GSM8K_RUBRIC = f"""
The final #### answer is the numeric key; the worked derivation is kept as reference evidence. Check its arithmetic
against the question.

{REFERENCE_CHECK}
"""

HARDMATH_RUBRIC = """
Check the question, reference solution, and ground_truths together. Symbolic regimes, approximations, boundary
conditions, and equations are part of the task.

Compare every requested regime or deliverable with the reference list. A key omitting a requested asymptotic regime is
a concrete mismatch.

Check limiting powers and coefficients before certifying asymptotic formulas; do not confuse necessary and sufficient
regimes or invent precision requirements.

This training source is not an evaluation benchmark. Hard mathematics alone is not a defect.
"""

HENDRYCKS_MATH_RUBRIC = """
Preserve the complete algebra problem, domains, quantifiers, units, and requested answer form.

The last boxed solution answer is the reference. Check short calculations and contradictions; ordered pairs and
half-open intervals are different answers.

Only the algebra train split is used. MATH test and MATH-500 remain evaluation sources and must not be merged into it.

Assess well-posedness independently of difficulty.
"""

MATH500_RUBRIC = f"""
Preserve tuple order, intervals, units, and mathematical domains. This official test subset is evaluation data.

{REFERENCE_CHECK}
"""

NUMINA_MATH_RUBRIC = f"""
The boxed solution conclusion is a generated reference; assess its derivation rather than assuming its correctness.

{REFERENCE_CHECK}
"""

RLVR_MATH_RUBRIC = f"""
Retain public few-shot worked examples and distinguish them from the final question. This selected split is training
data.

{REFERENCE_CHECK}
"""

SVAMP_RUBRIC = """
Identify the quantities and the operation the question actually requests. Check units and directionality.

Ignore irrelevant quantities. Distracting numbers alone do not make a task ambiguous.

Flag contradictions or missing quantities that prevent a unique numeric answer.
"""


def _fields(row: RawRow, keys: Sequence[str]) -> dict[str, Any]:
    return {key: row.data[key] for key in keys if key in row.data}


def _message_math_task(
    row: RawRow, messages: list[Mapping[str, Any]], answer: str, evidence: Mapping[str, Any]
) -> TaskSpec | ImportRejection:
    """Grade a math answer to every source message, not only the final one."""
    events = tuple(TextMessage(role=message["role"], content=message["content"]) for message in messages)
    task = math_answer_task(row, prompt="\n\n".join(event.content for event in events), answer=answer, evidence=evidence)
    if isinstance(task, ImportRejection):
        return task
    return task.model_copy(update={"context": ConversationInput(events=events)})


def convert_aime24(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    answer = row.data.get("answer")
    if not isinstance(answer, str) or not answer.strip().isdigit() or not 0 <= int(answer) <= 999:
        return source_defect("invalid_reference", "AIME answers must be integers from 0 through 999")
    return numeric_answer_task(row, prompt=row.data.get("problem"), answer=answer, tolerance_abs=0.0, tolerance_rel=0.0)


def convert_aime_1983_2024(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    return math_answer_task(
        row,
        prompt=row.data.get("Question"),
        answer=row.data.get("Answer"),
        evidence=_fields(row, ("ID", "Year", "Problem Number", "Part")),
    )


def asdiv_rows(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Read ASDiv ``Problem`` elements into their attributes and child fields."""
    with path.open("rb") as stream:
        root = ET.parse(stream).getroot()
    for item in root.iter("Problem"):
        yield {**item.attrib, **{child.tag: child.text or "" for child in item}}


def convert_asdiv(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    body, question, answer = (row.data.get(key) for key in ("Body", "Question", "Answer"))
    if not all(isinstance(value, str) and value.strip() for value in (body, question, answer)):
        return source_defect("missing_prompt_or_reference", "Body, Question and Answer are required")
    return math_answer_task(
        row,
        prompt=f"{body}\n\n{question}",
        answer=ASDIV_UNITS.sub("", str(answer)),
        evidence=_fields(row, ("Answer", "Formula", "Solution-Type", "Source", "Grade", "ID")),
    )


def convert_dapo_math(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    messages, reward = row.data.get("prompt"), row.data.get("reward_model")
    if not isinstance(messages, list) or not messages or not isinstance(reward, dict) or "ground_truth" not in reward:
        return source_defect("missing_prompt_or_reference", "prompt messages and reward_model ground_truth are required")
    evidence = _fields(row, ("reward_model", "data_source", "ability", "extra_info"))
    return _message_math_task(row, messages, str(reward["ground_truth"]), evidence)


def _problem_key(problem: str) -> str:
    """The casefolded problem text without whitespace; fix tables and lookups share it."""
    return re.sub(r"\s+", "", problem).casefold()


DEEPSCALER_REFERENCE_FIXES: dict[str, str] = {
    _problem_key(problem): answer
    for problem, answer in {
        # "3510" is not the closest multiple of 15 to 3500 (3495 is 5 away; 3510 is 10 away).
        "What multiple of 15 is closest to 3500?": "3495",
        # For these points on a unit regular tetrahedron, PQ^2 = 5/9. The shipped label is 2/3.
        (
            "Given a regular tetrahedron with vertices $A, B, C$, and $D$ and edge length 1, where point $P$ "
            "lies on edge $AC$ one third of the way from vertex $A$ to vertex $C$, and point $Q$ lies on edge "
            "$BD$ one third of the way from vertex $B$ to vertex $D$, calculate the least possible distance "
            "between points $P$ and $Q$."
        ): r"\frac{\sqrt{5}}{3}",
        # The upstream release carries this problem twice with labels 1000 and 2000; counting
        # b1 <= 3000 with b1 < b2, b3, b4 gives 1000 (exactly the b1 = 1 mod 3 class).
        (
            "Let $b_1, b_2, \\ldots$ be a sequence determined by the rule $b_n= \\frac{b_{n-1}}{3}$ if $b_{n-1}$ "
            "is divisible by 3, and $b_n = 2b_{n-1} + 2$ if $b_{n-1}$ is not divisible by 3. Determine how many "
            "positive integers $b_1 \\le 3000$ are such that $b_1$ is less than each of $b_2$, $b_3$, and $b_4$."
        ): "1000",
        # Same problem shipped with labels -3/4 and -4/3; the expression is identically -4/3 under the
        # constraint (p - q)(r - s)/((q - r)(s - p)) = 3/7.
        (
            "Let $p,$ $q,$ $r,$ $s$ be real numbers such that \\[\\frac{(p - q)(r - s)}{(q - r)(s - p)} = "
            "\\frac{3}{7}.\\]Find the sum of all possible values of \\[\\frac{(p - r)(q - s)}{(p - q)(r - s)}.\\]"
        ): r"-\frac{4}{3}",
        # 10!/(2^6 * 3^3) = 2100; the release also ships this problem labelled 1050 and 350.
        "Find $n$ such that $2^6 \\cdot 3^3 \\cdot n = 10!$.": "2100",
        # Residues mod 5: 20 + 20 from classes {1} and {2}, plus one element of class 0 = 41; the
        # release also ships 40 and 60.
        (
            "Let $T$ be a subset of $\\{1,2,3,...,100\\}$ such that no pair of distinct elements in $T$ has a "
            "sum divisible by $5$. What is the maximum number of elements in $T$?"
        ): "41",
    }.items()
}
"""Hand-verified label corrections for DeepScaleR rows (#12728): the key is the whitespace-stripped,
casefolded problem and the value is the corrected reference."""

DEEPSCALER_REJECTED_PROBLEMS: frozenset[str] = frozenset(
    _problem_key(problem)
    for problem in (
        # cos A + cos B cos C = sin B sin C < 1 on nondegenerate triangles, so no maximum exists; the
        # release ships this problem with two different labels (5/2 is impossible, 1/sqrt(2) is not the
        # supremum), so the reference is unusable rather than fixable.
        ("Among all triangles $ABC,$ find the maximum value of $\\cos A + \\cos B \\cos C.$"),
    )
)


def convert_deepscaler(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    problem, reference = row.data.get("problem"), row.data.get("answer")
    if not isinstance(problem, str):
        return math_answer_task(row, prompt=problem, answer=reference, evidence=_fields(row, SOLUTION_FIELDS))
    key = _problem_key(problem)
    if key in DEEPSCALER_REJECTED_PROBLEMS:
        return source_defect(
            "ill_posed_reference", "ill-posed problem: no maximum exists and the shipped labels disagree"
        )
    corrected = DEEPSCALER_REFERENCE_FIXES.get(key)
    if corrected is None or corrected == reference:
        return math_answer_task(row, prompt=problem, answer=reference, evidence=_fields(row, SOLUTION_FIELDS))
    # A hand-verified wrong label: grade against the corrected value and keep the shipped label as evidence.
    return math_answer_task(
        row,
        prompt=problem,
        answer=corrected,
        evidence={**_fields(row, SOLUTION_FIELDS), "shipped_reference": reference},
    )


def convert_gsm8k(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    question, answer = row.data.get("question"), row.data.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str) or "####" not in answer:
        return source_defect("missing_prompt_or_reference", "question and answer with #### final separator are required")
    return math_answer_task(row, prompt=question, answer=answer.rsplit("####", 1)[-1], evidence={"answer": answer})


def convert_hardmath(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    question, shipped = row.data.get("question"), row.data.get("ground_truths")
    if not isinstance(question, str) or not isinstance(shipped, str):
        return source_defect("missing_prompt_or_reference", "question and ground_truths strings are required")
    kind = row.data.get("question_type")
    if kind == HARDMATH_SYMBOLIC_TYPE and row.data.get("source") == HARDMATH_SYMBOLIC_SOURCE:
        answer = shipped
        if not all(name in question for name in ("a_{1}", "a_{2}", "a_{3}")):
            return source_defect("invalid_question", "Symbolic nondimensionalization requires the three coefficients")
        if not hardmath.symbolic_target_matches(question):
            return source_defect(
                "nondimensionalization_target_exponent_mismatch",
                "The target form's exponents do not match the printed polynomial's exponents",
            )
        boxed = extract_boxed(answer)
        if not boxed or not boxed.startswith(r"\epsilon="):
            return source_defect("invalid_reference", "Symbolic nondimensionalization requires an epsilon equation")
        return math_answer_task(
            row,
            prompt=f"{question}\n\n{HARDMATH_POSITIVE_PREMISE}",
            answer=boxed.removeprefix(r"\epsilon="),
            evidence=_fields(row, ("question", *SOLUTION_FIELDS)),
            positive_symbols=HARDMATH_SYMBOLIC_COEFFICIENTS,
        )
    if kind == HARDMATH_SYMBOLIC_TYPE:
        return source_defect("invalid_question", "Symbolic nondimensionalization requires the poly1_train source")
    extracted = row.data.get("extracted_answer")
    derivation = hardmath.repair(kind, question, shipped, extracted if isinstance(extracted, str) else "")
    if isinstance(derivation, str):
        reject = unsupported if derivation in HARDMATH_UNSUPPORTED_REASONS else source_defect
        return reject(derivation, HARDMATH_DROP_DETAILS[derivation])
    # The shipped answer is a numerical fit over a finite window, so it is kept as evidence only.
    evidence = {**_fields(row, SOLUTION_FIELDS), "shipped_reference": shipped, "derived_reference": derivation.detail}
    if kind == "nondimensionalization_numeric":
        return numeric_answer_task(
            row,
            prompt=question,
            answer=derivation.reference,
            tolerance_abs=0.5 * 10**-hardmath.DECIMAL_PLACES,
            tolerance_rel=0.0,
            evidence=evidence,
        )
    instruction = hardmath.ROOT_ANSWER_INSTRUCTION if kind == "polynomial_roots" else hardmath.REGIME_ANSWER_INSTRUCTION
    return math_answer_task(
        row,
        prompt=question,
        answer=derivation.reference,
        evidence=evidence,
        answer_format=PlainText(instruction=instruction),
    )


def convert_hendrycks_math(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    solution = row.data.get("solution")
    if isinstance(solution, str) and r"\boxed" not in solution:
        return unsupported("missing_final_answer", "A boxed final answer is required in solution")
    return math_answer_task(
        row,
        prompt=row.data.get("problem"),
        answer=solution,
        evidence=_fields(row, SOLUTION_FIELDS),
        answer_format=BOXED_ANSWER_FORMAT,
    )


def convert_math500(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    return math_answer_task(
        row,
        prompt=row.data.get("problem"),
        answer=row.data.get("answer"),
        evidence={key: row.data.get(key) for key in ("solution", "subject", "level", "unique_id")},
    )


def convert_numina_math(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    problem, solution = row.data.get("problem"), row.data.get("solution")
    if not isinstance(problem, str) or not isinstance(solution, str):
        return source_defect("missing_prompt_or_reference", "problem and solution strings are required")
    expected = extract_boxed(solution)
    if not expected:
        return unsupported("missing_final_answer", "Solution lacks a boxed conclusion")
    if PROOF_DEMAND.search(problem) and NUMINA_INEQUALITY.search(expected):
        # A boxed inequality concludes a requested proof; the answer comparator cannot check the derivation.
        return unsupported(
            "unsupported_proof_contract", "The requested inequality proof is outside the answer comparator"
        )
    return math_answer_task(
        row, prompt=problem, answer=expected, evidence={"solution": solution, "source": row.data.get("source")}
    )


def convert_rlvr_math(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    messages, expected = row.data.get("messages"), row.data.get("ground_truth")
    if not isinstance(messages, list) or not messages or not isinstance(expected, str):
        return source_defect("missing_prompt_or_reference", "messages and ground_truth strings are required")
    return _message_math_task(row, messages, expected, _fields(row, ("dataset", "constraint_type", "constraint")))


def convert_svamp(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    body, question = row.data.get("Body"), row.data.get("Question")
    if not isinstance(body, str) or not body.strip() or not isinstance(question, str) or not question.strip():
        return source_defect("missing_prompt", "Body and Question must be nonempty strings")
    return numeric_answer_task(
        row,
        prompt=f"{body.strip()} {question.strip()}",
        answer=row.data.get("Answer"),
        tolerance_abs=0.0,
        tolerance_rel=0.0,
    )


@dataclass(frozen=True)
class MathSource:
    """One SkyRL math source; ``controls=None`` for numeric answers the structural checks cover."""

    name: str
    source: HfSource | UrlSource
    convert: Converter
    intended_use: IntendedUse
    rubric: str
    controls: Controls | None = MATH_CONTROLS
    info: SourceInfo = field(kw_only=True)
    version: str = "1"
    """Recipe version; bumped when a source's conversion is repaired so its variant re-mints."""


SOURCES = (
    MathSource(
        "aime24",
        HfSource(
            "HuggingFaceH4/aime_2024",
            "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
            ("data/train-*.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_aime24,
        IntendedUse.EVAL,
        AIME24_RUBRIC,
        controls=None,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="aime24",
            upstream_name="HuggingFaceH4/aime_2024",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.HUGGINGFACEH4,
            family="math-answer",
            tags=("rlvr", "single-turn", "benchmark", "gym/aime"),
        ),
    ),
    MathSource(
        "aime_1983_2024",
        HfSource(
            "di-zhang-fdu/AIME_1983_2024",
            "3e2cc86390666c5c756622afc0eeb9e6194496bc",
            ("AIME_Dataset_1983_2024.csv",),
            SourceFormat.CSV,
        ),
        convert_aime_1983_2024,
        IntendedUse.EVAL,
        AIME_1983_2024_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="aime_1983_2024",
            upstream_name="di-zhang-fdu/AIME_1983_2024",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.DI_ZHANG_FDU,
            family="math-answer",
            tags=("rlvr", "single-turn", "benchmark", "license:mit", "gym/aime"),
        ),
    ),
    MathSource(
        "asdiv",
        UrlSource(
            f"https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/{ASDIV_REVISION}/dataset/ASDiv.xml",
            "ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929",
            "ASDiv.xml",
            SourceFormat.XML,
            read=asdiv_rows,
        ),
        convert_asdiv,
        IntendedUse.TRAIN,
        ASDIV_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="asdiv",
            upstream_name="chaochun/nlu-asdiv-dataset",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.ASDIV,
            family="math-answer",
            tags=("rlvr", "single-turn", "gym/aime"),
        ),
    ),
    MathSource(
        "dapo_math",
        HfSource(
            "BytedTsinghua-SIA/DAPO-Math-17k",
            "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
            ("data/dapo-math-17k.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_dapo_math,
        IntendedUse.TRAIN,
        DAPO_MATH_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="dapo_math",
            upstream_name="BytedTsinghua-SIA/DAPO-Math-17k",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.BYTEDTSINGHUA_SIA,
            family="math-answer",
            tags=("rlvr", "single-turn", "license:apache-2.0", "gym/aime"),
        ),
    ),
    MathSource(
        "deepscaler",
        HfSource(
            "agentica-org/DeepScaleR-Preview-Dataset",
            "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29",
            ("deepscaler.json",),
            SourceFormat.JSON,
        ),
        convert_deepscaler,
        IntendedUse.TRAIN,
        DEEPSCALER_RUBRIC,
        version="2",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="deepscaler",
            upstream_name="agentica-org/DeepScaleR-Preview-Dataset",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.AGENTICA_ORG,
            family="math-answer",
            tags=("rlvr", "single-turn", "license:mit", "gym/aime"),
        ),
    ),
    MathSource(
        "gsm8k",
        HfSource(
            "openai/gsm8k",
            "740312add88f781978c0658806c59bc2815b9866",
            ("main/train-00000-of-00001.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_gsm8k,
        IntendedUse.TRAIN,
        GSM8K_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="gsm8k",
            upstream_name="openai/gsm8k",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.OPENAI,
            family="math-answer",
            tags=("rlvr", "single-turn", "benchmark", "license:mit", "gym/gsm8k"),
        ),
    ),
    MathSource(
        "hardmath",
        HfSource(
            "pafitis/HARDMath_processed_training",
            "937e9f10356e31e854f6efb9a2507f1e200c8b25",
            ("data/train-00000-of-00001.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_hardmath,
        IntendedUse.TRAIN,
        HARDMATH_RUBRIC,
        # Version 2 derives each reference from the printed question instead of keeping the source's
        # numerical fit, and drops the rows whose reference cannot be derived.
        version="2",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="hardmath",
            upstream_name="pafitis/HARDMath_processed_training",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.PAFITIS,
            family="math-answer",
            tags=("rlvr", "single-turn", "gym/aime"),
        ),
    ),
    MathSource(
        "hendrycks_math",
        HfSource(
            "EleutherAI/hendrycks_math",
            "21a5633873b6a120296cce3e2df9d5550074f4a3",
            ("algebra/train-00000-of-00001.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_hendrycks_math,
        IntendedUse.TRAIN,
        HENDRYCKS_MATH_RUBRIC,
        # The tasks ask for a boxed answer and keep the whole reply for the comparator to extract.
        version="3",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="hendrycks_math",
            upstream_name="EleutherAI/hendrycks_math",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.ELEUTHERAI,
            family="math-answer",
            tags=("rlvr", "single-turn", "license:mit", "gym/aime"),
        ),
    ),
    MathSource(
        "math500",
        HfSource(
            "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ("test.jsonl",), SourceFormat.JSONL
        ),
        convert_math500,
        IntendedUse.EVAL,
        MATH500_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="math500",
            upstream_name="HuggingFaceH4/MATH-500",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.HUGGINGFACEH4,
            family="math-answer",
            tags=("rlvr", "single-turn", "benchmark", "gym/aime"),
        ),
    ),
    MathSource(
        "numina_math",
        HfSource(
            "AI-MO/NuminaMath-CoT",
            "9d8d210c9f6a36c8f3cd84045668c9b7800ef517",
            ("data/train-*.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_numina_math,
        IntendedUse.TRAIN,
        NUMINA_MATH_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="numina_math",
            upstream_name="AI-MO/NuminaMath-CoT",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.AI_MO,
            family="math-answer",
            tags=("rlvr", "single-turn", "license:apache-2.0", "gym/aime"),
        ),
    ),
    MathSource(
        "rlvr_math",
        HfSource(
            "allenai/RLVR-MATH",
            "bd2a93551b503a395fadd1a740d957559cfe6f3c",
            ("data/train-00000-of-00001.parquet",),
            SourceFormat.PARQUET,
        ),
        convert_rlvr_math,
        IntendedUse.TRAIN,
        RLVR_MATH_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="rlvr_math",
            upstream_name="allenai/RLVR-MATH",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.ALLENAI,
            family="math-answer",
            tags=("rlvr", "single-turn", "gym/aime"),
        ),
    ),
    MathSource(
        "svamp",
        HfSource(
            "ChilleD/SVAMP", "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef", ("data/train-*.parquet",), SourceFormat.PARQUET
        ),
        convert_svamp,
        IntendedUse.TRAIN,
        SVAMP_RUBRIC,
        controls=None,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="svamp",
            upstream_name="ChilleD/SVAMP",
            subset=None,
            build_path="MarinSkyRL",
            origin=SourceOrigin.CHILLED,
            family="math-answer",
            tags=("rlvr", "single-turn", "license:mit", "gym/aime"),
        ),
    ),
)


def math_source(source: MathSource) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=source.info,
        config=CurationRecipe(
            name=source.name,
            source=source.source,
            convert=source.convert,
            version=source.version,
            intended_use=source.intended_use,
            rubric=source.rubric,
            controls=source.controls,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [math_source(source) for source in SOURCES]
