# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conversation tasks whose final answer a verifyit mode grades in process.

Each helper takes the public prompt and reference values that a declaration extracts from its row,
checks that they are usable, and returns a task with its grader set, or a rejection naming the
defect. ``evidence`` is source material kept with the grader for review, never shown to the solver.
"""

import json
import re
from collections.abc import Mapping
from typing import Any

from shellbox.image import TaskResource
from verifyit.grade import InvalidTask
from verifyit.modes import grade_reasoning_gym
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_math import grade_math_candidate, math_reference_choice
from verifyit.numeric import numeric_literal
from verifyit.spec import (
    Constraint,
    ExactSpec,
    IfevalSpec,
    JsonSchemaSpec,
    MathSpec,
    MathType,
    McqSpec,
    NumericSpec,
    ReasoningGymSpec,
    SchemaFormat,
    Spec,
)

from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    NormalAnswerFormat,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskcompendium.submission import submission_instruction

EVIDENCE_PATH = "reference/source-evidence.json"

BOXED_ANSWER_FORMAT = PlainText(instruction=submission_instruction(Boxed()))
r"""The boxed instruction with the whole reply preserved.

The verifyit math comparator extracts the last ``\boxed{...}`` itself, and it must see the whole
reply: unwrapping first leaves only the box's last line, which grades the wrong expression. The
instruction is the one ``Boxed`` appends, so the appended turn is the boxed one the sources expect.
"""


def source_defect(reason: str, detail: str) -> ImportRejection:
    return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason=reason, detail=detail)


def unsupported(reason: str, detail: str) -> ImportRejection:
    return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=reason, detail=detail)


def nonempty_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def source_row(dataset: str, revision: str, index: int, importer_revision: str) -> RawRow:
    """A source row's provenance, keyed by dataset and row index."""
    return RawRow(
        id=f"{dataset}:{index}",
        source=Source(dataset=dataset, revision=revision, row=str(index), importer_revision=importer_revision),
        data={},
    )


def evidence_resource(evidence: Mapping[str, Any]) -> TaskResource:
    """Source fields retained beside the grader for review and audit."""
    return inline_resource(EVIDENCE_PATH, json.dumps(dict(evidence), ensure_ascii=False, sort_keys=True).encode())


def source_evidence(task: TaskSpec) -> dict[str, Any]:
    resource = next(resource for resource in task.resources.verifier if resource.path == EVIDENCE_PATH)
    return json.loads(resource_bytes(resource))


def answer_task(
    row: RawRow,
    *,
    prompt: str,
    spec: Spec,
    answer_type: AnswerType = AnswerType.TEXT,
    answer_format: NormalAnswerFormat | None = None,
    evidence: Mapping[str, Any] | None = None,
    resources: tuple[TaskResource, ...] = (),
    system: str | None = None,
) -> TaskSpec:
    """A conversation task graded in process by ``spec``, with an optional system instruction."""
    verifier = (*resources, *((evidence_resource(evidence),) if evidence else ()))
    package = verifyit_package(spec, verifier)
    events = (TextMessage(role="user", content=prompt),)
    if system is not None:
        events = (TextMessage(role="system", content=system), *events)
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=events),
        environment_requirements=EnvironmentRequirements(),
        resources=ResourceGroups(verifier=package.resources),
        answer_type=answer_type,
        answer_format=answer_format if answer_format is not None else PlainText(),
        grader=package.grader,
    )


PROOF_DEMAND = re.compile(r"\b(?:prove|show)\s+that\b", re.IGNORECASE)
QED_MARKER = re.compile(r"\\(?:square|blacksquare)|\bqed\b", re.IGNORECASE)


def demands_proof(problem: str, answer: str) -> bool:
    """Whether the public problem asks for a proof, or the reference closes one."""
    return bool(PROOF_DEMAND.search(problem) or QED_MARKER.search(answer))


def math_type(expected: str) -> MathType:
    """Keep structured mathematical answers distinct from scalar values."""
    choice = math_reference_choice(expected)
    if choice is not None:
        _, expected = choice
    if expected.startswith("[") and expected.endswith("]"):
        return MathType.LIST
    if expected.startswith(("[", "(")) and expected.endswith(("]", ")")) and "," in expected:
        return MathType.TUPLE if expected.startswith("(") and expected.endswith(")") else MathType.INTERVAL
    if expected.startswith((r"\{", "{")):
        return MathType.SET
    if "=" in expected or r"\approx" in expected:
        return MathType.EQUATION
    return MathType.SCALAR


def reasoning_gym_task(
    row: RawRow,
    *,
    system: str | None = None,
    prompt: Any,
    dataset: Any,
    entry: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> TaskSpec | ImportRejection:
    """Grade a reply with the reasoning-gym dataset's own scorer and the generated entry.

    The entry is private: it carries the reference answer the solver must not see.
    """
    question = nonempty_text(prompt)
    if question is None:
        return source_defect("missing_prompt", "The problem must be a nonempty string")
    if not isinstance(dataset, str) or not dataset:
        return source_defect("invalid_reference", "The reference must name its reasoning-gym dataset")
    if not isinstance(entry, Mapping) or "metadata" not in entry:
        return source_defect("invalid_reference", "The reasoning-gym entry must be an object with a metadata field")
    spec = ReasoningGymSpec(dataset=dataset)
    entry_resource = inline_resource(spec.entry, json.dumps(dict(entry), allow_nan=False, sort_keys=True).encode())
    try:
        grade_reasoning_gym.validate_reasoning_gym(spec)
    except InvalidTask as error:
        return source_defect("invalid_reference", str(error))
    return answer_task(row, prompt=question, spec=spec, resources=(entry_resource,), evidence=evidence, system=system)


def math_answer_task(
    row: RawRow,
    *,
    system: str | None = None,
    prompt: Any,
    answer: Any,
    evidence: Mapping[str, Any] | None = None,
    positive_symbols: tuple[str, ...] = (),
    answer_format: NormalAnswerFormat | None = None,
) -> TaskSpec | ImportRejection:
    """Grade a symbolic math answer; a boxed reference is unwrapped.

    Positive symbols must also be stated in the public prompt. ``Boxed()`` declares the boxed
    answer format, matching the comparator's last-boxed-else-last-line contract when the task's
    own text demands ``\\boxed{}``.
    """
    problem, reference = nonempty_text(prompt), nonempty_text(answer)
    if problem is None:
        return source_defect("missing_prompt", "The problem must be a nonempty string")
    if reference is None:
        return source_defect("invalid_reference", "The reference answer must be a nonempty string")
    expected = extract_boxed(reference) or reference
    spec = MathSpec(
        expected=expected,
        math_type=math_type(expected),
        positive_symbols=positive_symbols,
    )
    try:
        # Anchored grading validates the reference value before it inspects the reply.
        grade_math_candidate(spec, "")
    except InvalidTask as error:
        return source_defect("invalid_reference", str(error))
    return answer_task(
        row,
        prompt=problem,
        spec=spec,
        answer_format=answer_format,
        evidence=evidence,
        system=system,
    )


def numeric_answer_task(
    row: RawRow,
    *,
    prompt: Any,
    answer: Any,
    tolerance_abs: float,
    tolerance_rel: float,
    evidence: Mapping[str, Any] | None = None,
) -> TaskSpec | ImportRejection:
    """Grade a numeric literal within absolute and relative tolerances."""
    problem = nonempty_text(prompt)
    if problem is None:
        return source_defect("missing_prompt", "The problem must be a nonempty string")
    reference = answer.strip() if isinstance(answer, str) else str(answer) if isinstance(answer, int | float) else None
    try:
        if reference is None:
            raise ValueError("missing")
        numeric_literal(reference)
    except ValueError:
        return source_defect("invalid_reference", f"The reference answer is not numeric: {answer!r}")
    return answer_task(
        row,
        prompt=problem,
        spec=NumericSpec(reference, tolerance_abs=tolerance_abs, tolerance_rel=tolerance_rel),
        answer_type=AnswerType.NUMBER,
        evidence=evidence,
    )


def mcq_task(
    row: RawRow, *, prompt: Any, answer: Any, options: int, evidence: Mapping[str, Any] | None = None
) -> TaskSpec | ImportRejection:
    """Grade an option letter; ``prompt`` already lists the ``options`` labeled choices."""
    question, letter = nonempty_text(prompt), nonempty_text(answer)
    if question is None:
        return source_defect("missing_prompt", "The question must be a nonempty string")
    if letter is None or len(letter) != 1 or not "A" <= letter.upper() < chr(65 + options):
        return source_defect("invalid_reference", f"The key must be one of {options} option letters: {answer!r}")
    return answer_task(row, prompt=question, spec=McqSpec(letter.upper(), options=options), evidence=evidence)


def exact_answer_task(
    row: RawRow,
    *,
    system: str | None = None,
    prompt: Any,
    answers: tuple[str, ...],
    ignore_case: bool,
    evidence: Mapping[str, Any] | None = None,
) -> TaskSpec | ImportRejection:
    """Grade an answer equal to one of ``answers`` after whitespace normalization."""
    question = nonempty_text(prompt)
    if question is None:
        return source_defect("missing_prompt", "The question must be a nonempty string")
    if not answers or not all(nonempty_text(item) for item in answers):
        return source_defect("invalid_reference", "Accepted answers must be nonempty strings")
    return answer_task(
        row,
        prompt=question,
        spec=ExactSpec(tuple(answers), ignore_case=ignore_case),
        evidence=evidence,
        system=system,
    )


def instruction_constraints(names: Any, parameters: Any) -> tuple[Constraint, ...]:
    """Validate aligned IFEval instruction ids and argument objects, dropping null arguments."""
    if (
        not isinstance(names, list)
        or not isinstance(parameters, list)
        or len(names) != len(parameters)
        or not names
        or not all(
            isinstance(name, str) and (arguments is None or isinstance(arguments, dict))
            for name, arguments in zip(names, parameters, strict=True)
        )
    ):
        raise ValueError("Instruction names and parameter objects must be nonempty and aligned")
    return tuple(
        Constraint(name, {key: value for key, value in (arguments or {}).items() if value is not None})
        for name, arguments in zip(names, parameters, strict=True)
    )


def ifeval_task(
    row: RawRow,
    *,
    prompt: Any,
    constraints: tuple[Constraint, ...],
    evidence: Mapping[str, Any] | None = None,
) -> TaskSpec | ImportRejection:
    """Grade the fraction of instruction-following constraints the reply satisfies."""
    instruction = nonempty_text(prompt)
    if instruction is None:
        return source_defect("missing_prompt", "The instruction must be a nonempty string")
    if not constraints:
        return unsupported("invalid_constraints", "At least one constraint is required")
    return answer_task(row, prompt=instruction, spec=IfevalSpec(constraints=constraints), evidence=evidence)


def json_schema_task(
    row: RawRow,
    *,
    prompt: Any,
    schema: Any,
    schema_format: SchemaFormat,
    evidence: Mapping[str, Any] | None = None,
) -> TaskSpec | ImportRejection:
    """Grade a reply against ``schema`` (serialized schema text), shipped as the grader's ``schema.json``."""
    instruction, document = nonempty_text(prompt), nonempty_text(schema)
    if instruction is None:
        return source_defect("missing_prompt", "The instruction must be a nonempty string")
    if document is None:
        return source_defect("invalid_schema", "The schema must be nonempty text")
    return answer_task(
        row,
        prompt=instruction,
        spec=JsonSchemaSpec(schema="schema.json", format=schema_format),
        evidence=evidence,
        resources=(inline_resource("schema.json", document.encode()),),
    )
