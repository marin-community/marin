# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove instruction-following sources, graded in process by verifyit.

The IFEval source's constraints map directly to verifyit's IFEval checks, except that the response
language is graded with verifyit's language detector; the reward is 1 only when all of them pass.
Structured tasks accept any schema-valid instance. Conversion excludes malformed, vacuous or
contradictory schemas and conflicting public language requirements.
"""

import json
import re

from finestore.rl.status_taxonomy import DataRestriction
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from taskcompendium.convert.answers import ifeval_task, json_schema_task, source_defect, unsupported
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.convert.json_schema import required_object_conflicts
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow
from verifyit.grade import InvalidTask
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import Constraint, SchemaFormat

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter, tasktrove_source
from experiments.post_training.task_curation.datasets.tasktrove.conversion.json_schemas import is_trivial
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

IFEVAL_CONFIG = "laion__nemotron-gym-instruction-following-v3"
STRUCTURED_CONFIG = "laion__nemotron-gym-instruction-following-structured-v3"

SHELL_PREAMBLE = "You are running in a shell-based sandbox."
PREAMBLE_SEPARATOR = "\n---\n"
IFEVAL_REWRITE_REASON = "Remove the source's shell answer-file preamble"
EXCLUSIVE_LANGUAGE = ("Your ENTIRE response should be in ", "no other language is allowed")
NON_LATIN_LANGUAGES = frozenset({"ar", "bg", "bn", "he", "hi", "ja", "ko", "ne", "ru", "ta", "te", "th", "zh"})
SOURCE_LANGUAGE_CONSTRAINT = "language:response_language"
DETECTED_LANGUAGE_CONSTRAINT = "harness:response_language"
"""The source's own name selects a check that one hint word or any non-ASCII script passes."""
MIN_DETECTABLE_LETTERS = 3
"""The source also asks for fewer than 2 or 3 letters, where the detector rejects most right answers."""
LATIN_WORD = re.compile(r"[A-Za-z]+")
POSITIONAL_WORDS = {
    "first_word:first_word_answer": "first_word",
    "first_word:first_word_sent": "first_word",
    "last_word:last_word_answer": "last_word",
    "last_word:last_word_sent": "last_word",
    "length_constraints:nth_paragraph_first_word": "first_word",
}
"""Constraints that require a specific word, mapped to the parameter naming it."""

JSON_DELIVERY = ("Write your final JSON to `/app/answer.txt`.", "Return your final JSON in the assistant response.")
STRUCTURED_REWRITE_REASON = "Replace the source's answer-file delivery with an answer in the assistant response"

IFEVAL_RUBRIC = """
Identify the underlying content request independently of the formatting constraints. A topic fragment, random text, or
missing question is not an answerable task; do not invent what the user meant.

Check that the content request and ALL constraints can be satisfied together. Reject contradictory counts and answer
formats that cannot express the requested answer, even if the formal checker can pass.

Reject requests depending on absent documents, profiles, prior turns, or unavailable tools. Asking for clarification is
not a complete answer to a missing-input task.

Distinguish an actual missing-input deliverable from a capability/setup question such as 'could you review an email for
me?'; that question can be answered by requesting the email. A promised but absent article needed for an actual summary
or analysis remains missing context.

Apply language requirements literally. ENTIRELY or ONLY in one language conflicts with mandatory words from another
language unless an explicit exception is supplied. Do not invent an exception. A question written in Chinese does not
by itself require an exclusively Chinese answer.

Structural markers (P.S., markdown delimiters), mathematical notation, and code syntax are not foreign lexical words.
Treat unclear marker case or delimiter precedence as uncertainty; do not invent an exception to an explicit prohibition
on capitals, punctuation, or trailing characters.

Multilingual requests, spelling errors, and hard but feasible constraints alone are not defects. Require a meaningful,
comprehensible answer; flag constraints that destroy that answer rather than merely making it difficult or unusual.

Check the hidden constraint identifiers and parameters against the public wording. The checker measures formal
compliance only; it does not certify factual correctness or semantic usefulness.

For a constraint-only verifier, reference_status concerns agreement between public constraints and checker
configuration. There is no canonical answer key; its absence alone is not missing context, a reason for
reference_status=unknown, or a reason to downgrade a clearly answerable task.

Distinguish a contradiction in the written instructions from impossibility under the checker. The shared checks count a
letter or digit followed by any letters, digits and combining marks, with any apostrophes and zero-width joiners or
non-joiners inside it, as one word, so a hyphen separates words and an unbroken run of Han or kana characters is one
word, except in a check that compares words, where each such letter is one word. Keyword checks find a keyword that no
letter or digit precedes, directly or through combining marks, and no letter, digit or combining mark follows, so an
underscore next to it does not hide it; Han and kana letters do not count here. A sentence ends at a line break, at a
Chinese, Japanese, Devanagari, Arabic, Armenian or Ethiopic sentence-final mark, and at ., !, ? or an ellipsis before
whitespace, after any closing quotes or brackets. Outside detectable_format:sentence_hyphens, the dot of an abbreviation
such as "Dr." ends a sentence too. The language check requires the main language detected in the whole reply to be the
requested one, and change_case:english_capital and change_case:english_lowercase look only at letter case. Passing a
check does not repair a bad prompt.

Shared checker details: copy:repeat_phrase requires exactly N copies of the phrase, each with one word other than the
first and last replaced. letters:letter_counting counts letters of every script, so each Han character is one letter.
startend:end_checker matches the phrase ignoring letter case, with no word after it, so a closing quote or Markdown
markup may follow it. detectable_format:sentence_hyphens fails any line break in the reply. Use these facts to identify
concrete prompt/checker mismatches; under-enforcement alone does not make an otherwise meaningful content request
unanswerable.

Assess whether a short answer can still convey the requested content. Do not infer impossibility just because a story
must be compressed or a constraint makes the task difficult. Use quality=good and high confidence when there is no
material defect; reserve uncertainty for a specific unresolved issue.
"""

STRUCTURED_RUBRIC = """
The opening Evaluation contract is authoritative: any schema-valid instance is acceptable, and unstated values may be
chosen. Do not misclassify this as extraction of one hidden reference document.

Flag contradictory lower-priority extraction or grounding instructions as ambiguity when they can confuse a solver.
Remove them in a separate rewrite, preserving the authoritative contract and all supplied facts.

The public JSON Schema must match the grader's schema. Never relax a required field, type, enum, or bound.

Compare complete object structure, including root type, required, additionalProperties, and definitions. Matching
nested field definitions is insufficient when the public schema is only a property map and the grader's schema adds
hidden root requirements. Cite a specific omitted constraint rather than claiming the schemas are identical without
checking them.

Check satisfiability: required properties forbidden by additionalProperties=false make a mandatory object impossible.
Check mandatory nested objects too. Meta-schema validity does not prove that an instance exists. Misplaced keywords may
be ignored rather than making the schema unsatisfiable.

Require meaningful fields, not only formally valid strings: a contact phone pattern excluding all digits cannot express
the described phone number. The any-valid-instance contract does not make that defect disappear. Do not invent units
or facts when a numeric field cannot represent stated content.

Flag quote-all-values boilerplate when it contradicts required numeric or boolean types. This can need a wording repair
while preserving the authoritative contract and the exact schema. Ordinary restructuring language subordinate to a
clear generation contract is not by itself a defect.

A schema-valid instance demonstrates structural feasibility only. The grader does not enforce grounding or format
annotations; report a mismatch if the prompt requires checks the grader does not implement.
"""


def language_conflicts(prompt: str, constraints: tuple[Constraint, ...]) -> list[str]:
    """Mandatory Latin words that an explicitly exclusive non-Latin response language forbids.

    This bounded rule does not infer a language from the question or classify foreign words across
    languages sharing a script.
    """
    if not all(phrase in prompt for phrase in EXCLUSIVE_LANGUAGE):
        return []
    languages = {
        constraint.params.get("language")
        for constraint in constraints
        if constraint.name == DETECTED_LANGUAGE_CONSTRAINT
    }
    if not languages & NON_LATIN_LANGUAGES:
        return []
    words = (
        constraint.params.get(parameter)
        for constraint in constraints
        if (parameter := POSITIONAL_WORDS.get(constraint.name)) is not None
    )
    return [word for word in words if isinstance(word, str) and LATIN_WORD.fullmatch(word)]


def language_undetectable(constraints: tuple[Constraint, ...]) -> bool:
    """Whether a reply short enough for its letter limit is too short to detect its language."""
    return any(constraint.name == DETECTED_LANGUAGE_CONSTRAINT for constraint in constraints) and any(
        constraint.name == "letters:letter_counting"
        and constraint.params.get("relation") == "less than"
        and constraint.params["N"] <= MIN_DETECTABLE_LETTERS
        for constraint in constraints
    )


def convert_ifeval(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return source_defect("missing_input", "Instruction and verifier_data are required")
    prompt = instruction
    if prompt.startswith(SHELL_PREAMBLE):
        _, separator, prompt = prompt.partition(PREAMBLE_SEPARATOR)
        if not separator:
            return unsupported("unknown_wrapper", "The shell preamble has no task separator")
    names, parameters = data.get("instruction_id_list"), data.get("kwargs")
    if not isinstance(names, list) or not isinstance(parameters, list) or len(names) != len(parameters):
        return unsupported("invalid_constraints", "Constraint names and parameters must align")
    if not all(
        isinstance(name, str) and isinstance(params, dict) for name, params in zip(names, parameters, strict=True)
    ):
        return unsupported("invalid_constraints", "Constraint names and parameters must be objects")
    constraints = tuple(
        Constraint(name=DETECTED_LANGUAGE_CONSTRAINT if name == SOURCE_LANGUAGE_CONSTRAINT else name, params=params)
        for name, params in zip(names, parameters, strict=True)
    )
    try:
        resolve_checks(constraints)
    except (InvalidTask, ValueError) as error:
        return unsupported("invalid_constraints", str(error))
    conflicts = language_conflicts(prompt, constraints)
    if conflicts:
        return source_defect(
            "exclusive_language_positional_word",
            f"Exclusive non-Latin response language conflicts with mandatory Latin words {conflicts!r}",
        )
    if language_undetectable(constraints):
        return unsupported("undetectable_language", "The letter limit is too low to detect the response language")
    task = ifeval_task(row, prompt=prompt.strip(), constraints=constraints)
    if isinstance(task, ImportRejection):
        return task
    task = task.model_copy(update={"tags": ("instruction-following", "ifeval", "nemotron")})
    return rewritten_task(task, original=instruction, reason=IFEVAL_REWRITE_REASON)


def convert_structured(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return source_defect("missing_input", "Instruction and verifier_data are required")
    schema = data.get("schema")
    if data.get("schema_type") != "json" or not isinstance(schema, dict):
        return unsupported("unsupported_schema", "Expected an explicit JSON Schema object")
    try:
        validator_for(schema).check_schema(schema)
    except SchemaError as error:
        return source_defect("invalid_schema", str(error))
    if is_trivial(schema):
        return source_defect("null_grader", "Schema has no properties or required fields to check")
    conflicts = required_object_conflicts(schema)
    if conflicts:
        return source_defect("unsatisfiable_schema", "; ".join(conflicts))
    task = json_schema_task(
        row,
        prompt=instruction.replace(*JSON_DELIVERY),
        schema=json.dumps(schema),
        schema_format=SchemaFormat.JSON,
    )
    if isinstance(task, ImportRejection):
        return task
    task = task.model_copy(update={"tags": ("instruction-following", "structured-output", "json-schema", "nemotron")})
    return rewritten_task(task, original=instruction, reason=STRUCTURED_REWRITE_REASON)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=IFEVAL_CONFIG,
                upstream_name=IFEVAL_CONFIG,
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn"),
                notes=(
                    "IFEval-style deterministic checkers. Filter rows with empty constraint lists "
                    "(vacuous pass) at conversion."
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-ifeval",
                source=tasktrove_source(IFEVAL_CONFIG),
                convert=TaskTroveConverter(IFEVAL_CONFIG, convert_ifeval),
                version="3",
                intended_use=IntendedUse.TRAIN,
                rubric=IFEVAL_RUBRIC,
            ),
        ),
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=STRUCTURED_CONFIG,
                upstream_name=STRUCTURED_CONFIG,
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn"),
                notes="Any schema-valid instance is accepted, and jsonschema does the grading.",
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-structured",
                source=tasktrove_source(STRUCTURED_CONFIG),
                convert=TaskTroveConverter(STRUCTURED_CONFIG, convert_structured),
                version="2",
                intended_use=IntendedUse.TRAIN,
                rubric=STRUCTURED_RUBRIC,
                controls=Controls(),
            ),
        ),
    ]
