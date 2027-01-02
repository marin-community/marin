# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove instruction-following sources, graded in process by verifyit.

The IFEval source's constraints map directly to verifyit's IFEval checks; the reward is 1 only when
all of them pass. Structured tasks accept any schema-valid instance. Citation tasks require each
document part the source names, in any documented marker form. Freeform-formatting tasks carry at
least one line matching one of the repaired prompt format patterns; the source's unstated match
threshold is not carried into the grader. Conversion excludes malformed, vacuous or contradictory
schemas and conflicting public language requirements.
"""

import json
import re
from types import MappingProxyType

from finestore.rl.status_taxonomy import DataRestriction
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from taskcompendium.convert.answers import answer_task, ifeval_task, json_schema_task, source_defect, unsupported
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.convert.json_schema import required_object_conflicts
from taskcompendium.models import StatedFormat, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow
from verifyit.grade import InvalidTask
from verifyit.modes.grade_citation import PART_MARKER, validate_citation
from verifyit.modes.grade_format_regex import validate_format_regex
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import CitationSpec, Constraint, FormatRegexSpec, SchemaFormat

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter, tasktrove_source
from experiments.post_training.task_curation.datasets.tasktrove.conversion.json_schemas import is_trivial
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

IFEVAL_CONFIG = "laion__nemotron-gym-instruction-following-v3"
STRUCTURED_CONFIG = "laion__nemotron-gym-instruction-following-structured-v3"
CITATION_CONFIG = "laion__nemotron-gym-instruction-following-citation-v2"
FREEFORM_CONFIG = "laion__nemotron-gym-instruction-following-freeform-v2"
BUILD_PATH = "Task Trove"
FAMILY = "instruction-following"

SHELL_PREAMBLE = "You are running in a shell-based sandbox."
PREAMBLE_SEPARATOR = "\n---\n"
IFEVAL_REWRITE_REASON = "Remove the source's shell answer-file preamble"
EXCLUSIVE_LANGUAGE = ("Your ENTIRE response should be in ", "no other language is allowed")
NON_LATIN_LANGUAGES = frozenset({"ar", "bg", "bn", "he", "hi", "ja", "ko", "ne", "ru", "ta", "te", "th", "zh"})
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
such as "Dr." ends a sentence too. The language check is approximate, and change_case:english_capital and
change_case:english_lowercase look only at letter case. Passing a check does not repair a bad prompt.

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

CITATION_RUBRIC = """
The task supplies document parts labelled [Part N] and asks one question about them. Judge the question against the
parts alone: a question that depends on an absent page, search results, or the reader's outside knowledge is not
answerable from the supplied text.

The grading contract is a citation check, not a fact check. Its needles name the parts the answer must cite, so compare
them with the parts that actually support the answer. Flag a required part that does not carry the answer, a part that
cites something unrelated, and a required set that misses the part the question turns on.

The instruction must name one citation convention that the grader accepts, in the form the documents use, such as
[ref:N] or [web:N]. Flag an instruction that demands a convention no accepted marker form expresses, contradicts the
document's own [Part N] labels, or asks for a marker with a number the document does not offer.

An answer that copies the required marker without answering the question is a defect of the source, not of the format.
Flag parts that state the answer verbatim as an answer leak only when that makes the task trivial rather than a
citation exercise.

Do not invent a reference answer: the marker check certifies citation compliance alone. Use the highest confidence
when the question, the required parts, and the markers agree; report uncertainty only for a specific defect.
"""

FREEFORM_RUBRIC = """
Check that the question and its formatting instruction can be satisfied together and that the
document supplies what the question asks for. A formatting instruction that contradicts itself or
the document is a defect.

The grader checks the requested line format only; it does not verify factual content or the number
of items. A prompt that names no required line count is satisfied by a compliant formatted answer,
so do not treat the source's former hidden match threshold as part of the contract.

A topic fragment, missing document, or absent prior turns is not an answerable task; do not invent
what the user meant. Hard but feasible formatting requests are not defects.
"""

FREEFORM_REWRITE_REASON = "Remove the source's shell answer-file preamble and drop the unstated match threshold"

# The merged rewrite drops the shell preamble and adds the marker disclosure our branch introduced,
# so the reason names both halves of what the prompt now says.
CITATION_REWRITE_REASON = "Remove the source's shell answer-file preamble, then disclose the required citation markers"
CITATION_REQUIRED = (
    "\n\nRequired citations: your answer must include all of these citation markers: {markers}. "
    "Cite only document parts listed above; an equivalent citation marker for the same part number is also accepted."
)
CITATION_NEEDLE_REPAIRS = MappingProxyType(
    {
        "nemotron-rl-instruction-following-citation-formatting-v1-fe2eda26eb14.tar.gz": ("[web:1]", "[web:4]"),
        "nemotron-rl-instruction-following-citation-formatting-v1-29c266d0e062.tar.gz": (
            "[web:1]",
            "[web:4]",
            "[web:5]",
            "[web:6]",
        ),
    }
)
"""Reviewed repairs for the two source rows whose needles name parts the document does not offer.

The first row's needles name quiz items 2 and 30, which live in parts 1 and 4. The second row repeats the
leading digit of a valid part 1 marker as ``[web:11]``. Both repairs match the supporting parts and the
stored teacher answers.
"""
INVALID_VERIFIER_DATA = "invalid_verifier_data"
PART_HEADING = re.compile(rf"^[ \t]*{PART_MARKER.pattern}", re.MULTILINE)
"""A supplied part's heading: a ``[Part N]`` label that opens its own line."""

DASH_CHARACTERS = "-\u2010\u2011\u2012\u2013\u2014\u2212"
"""Hyphen and dash forms a prompt calls a dash or hyphen; they style the same marker line."""

FORMAT_PATTERN_REPAIRS = MappingProxyType(
    {
        r"^\|.+\|": r"^\|?.+\|.*$",
        r"\|[-:]+\|": r"\|\s*[-:\u2013\u2014]+\s*\|",
        r"^-{3,}\s*$": rf"^[{DASH_CHARACTERS}]{{3,}}\s*$",
        r"^---\s*$": rf"^(?:-{{3,}}|[{DASH_CHARACTERS}]{{1,3}})\s*$",
        r"^[A-Z][A-Z\s]{2,}:": r"^[A-Z][A-Z0-9\s&'./-]*:",
        r"^### .{3,40}$": r"^###\s+.+$",
        r"^## .{3,40}$": r"^##\s+.+$",
        r"^#{1,4} .+": r"^#{1,4}\s+.+",
        r"^.{2,30}:\s+.+": r"^[^:\n]+:\s+.+",
        r"^.{2,30}\s*->\s*.+": r"^[^\n]+?\s*->\s*.+",
        r"^.{2,30}\s*=\s*.+": r"^[^\n]+?\s*=\s*.+",
        r"^→ .+": r"^\s*(?:\[[^\]]+\]\s*)?→\s+.+",
        r"^- .+": rf"^[{DASH_CHARACTERS}]\s+.+",
        r"^- \*\*.+\*\*": rf"^[{DASH_CHARACTERS}]\s+\*\*.+\*\*",
        r"^-- .+": rf"^(?:--|[{DASH_CHARACTERS}]{{2}})\s+.+",
        r"^\(\d+\) .+": r"\(\d+\)\s+\S",
        r"^\d+\) .+": r"^\d+\)\.?\s+\S",
        r"^\d+\. .+": r"^\d+\.\s+\S",
        r"^\d+\. \*\*.+\*\*": r"^\d+\.\s+\*\*.+\*\*",
        r"^\* .+": r"^\*\s+.+",
        r"^[ivxlcdm]+[.)]\ .+": r"^[ivxlcdm]+[.)]\s+.+",
        r"^[a-z]\. .+": r"^[a-z]\.\s+.+",
    }
)
"""Prompt-compliant variants the source regex rejected, keyed by the source pattern.

The source's generated verifier required a hidden line count above the number of patterns and
sometimes rejected formatting the prompt itself shows, such as tables without outer pipes,
arbitrary-length keys or headings, dash characters the prompt names, or inline numbered items.
Patterns absent from this mapping keep their source expression.
"""


def missing_input() -> ImportRejection:
    """The rejection for a row without the instruction or verifier data a conversion needs."""
    return source_defect("missing_input", "Instruction and verifier_data are required")


def shell_body(instruction: str) -> str | ImportRejection:
    """The task body after a shell wrapper's separator, or the rejection when it has none.

    An instruction that does not open with the wrapper is already a task body.
    """
    if not instruction.startswith(SHELL_PREAMBLE):
        return instruction
    _, separator, body = instruction.partition(PREAMBLE_SEPARATOR)
    if not separator:
        return unsupported("unknown_wrapper", "The shell preamble has no task separator")
    return body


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
        if constraint.name == "language:response_language"
    }
    if not languages & NON_LATIN_LANGUAGES:
        return []
    words = (
        constraint.params.get(parameter)
        for constraint in constraints
        if (parameter := POSITIONAL_WORDS.get(constraint.name)) is not None
    )
    return [word for word in words if isinstance(word, str) and LATIN_WORD.fullmatch(word)]


def convert_ifeval(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return missing_input()
    prompt = shell_body(instruction)
    if isinstance(prompt, ImportRejection):
        return prompt
    names, parameters = data.get("instruction_id_list"), data.get("kwargs")
    if not isinstance(names, list) or not isinstance(parameters, list) or len(names) != len(parameters):
        return unsupported("invalid_constraints", "Constraint names and parameters must align")
    if not all(
        isinstance(name, str) and isinstance(params, dict) for name, params in zip(names, parameters, strict=True)
    ):
        return unsupported("invalid_constraints", "Constraint names and parameters must be objects")
    constraints = tuple(Constraint(name=name, params=params) for name, params in zip(names, parameters, strict=True))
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
    task = ifeval_task(row, prompt=prompt.strip(), constraints=constraints)
    if isinstance(task, ImportRejection):
        return task
    task = task.model_copy(update={"tags": (FAMILY, "ifeval", "nemotron")})
    return rewritten_task(task, original=instruction, reason=IFEVAL_REWRITE_REASON)


def convert_structured(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return missing_input()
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
    task = task.model_copy(update={"tags": (FAMILY, "structured-output", "json-schema", "nemotron")})
    return rewritten_task(task, original=instruction, reason=STRUCTURED_REWRITE_REASON)


def part_count(prompt: str) -> int | None:
    """The highest part number a prompt offers, from its ``[Part N]`` headings, or ``None`` when it offers none.

    Only a label that opens a line heads a supplied part. The same marker quoted inside an example or
    a question does not name a part the prompt supplies, so it cannot raise the count.
    """
    found = [int(match.group("part")) for match in PART_HEADING.finditer(prompt)]
    return max(found) if found else None


def convert_citation(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return missing_input()
    prompt = shell_body(instruction)
    if isinstance(prompt, ImportRejection):
        return prompt
    if data.get("mode") != "all_of" or data.get("case_sensitive") is not True:
        return unsupported(
            "unsupported_verifier", "Expected an all_of marker check that matches its markers case-sensitively"
        )
    needles = data.get("needles")
    if not isinstance(needles, list):
        return source_defect(INVALID_VERIFIER_DATA, "Needles must be a list of marker strings")
    repaired = CITATION_NEEDLE_REPAIRS.get(row.data.get("path"))
    needles = tuple(repaired if repaired is not None else needles)
    count = part_count(prompt)
    spec = CitationSpec(needles, count)
    try:
        validate_citation(spec)
    except InvalidTask as error:
        return source_defect(INVALID_VERIFIER_DATA, str(error))
    markers = ", ".join(f"`{needle}`" for needle in needles)
    disclosed = f"{prompt.strip()}{CITATION_REQUIRED.format(markers=markers)}"
    task = answer_task(row, prompt=disclosed, spec=spec)
    task = task.model_copy(update={"tags": (FAMILY, "citation", "nemotron")})
    return rewritten_task(task, original=instruction, reason=CITATION_REWRITE_REASON)


def convert_freeform(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return missing_input()
    prompt = shell_body(instruction)
    if isinstance(prompt, ImportRejection):
        return prompt
    patterns = data.get("verify_regex")
    if not isinstance(patterns, list) or not patterns or not all(isinstance(pattern, str) for pattern in patterns):
        return source_defect(INVALID_VERIFIER_DATA, "verify_regex must be a nonempty list of strings")
    minimum = data.get("verify_min_matches")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        return source_defect(INVALID_VERIFIER_DATA, "verify_min_matches must be a positive integer")
    repaired = tuple(FORMAT_PATTERN_REPAIRS.get(pattern, pattern) for pattern in patterns)
    spec = FormatRegexSpec(patterns=repaired, min_matches=1)
    try:
        validate_format_regex(spec)
    except InvalidTask as error:
        return source_defect(INVALID_VERIFIER_DATA, str(error))
    task = answer_task(row, prompt=prompt.strip(), spec=spec, answer_format=StatedFormat())
    task = task.model_copy(update={"tags": (FAMILY, "format-regex", "nemotron")})
    return rewritten_task(task, original=instruction, reason=FREEFORM_REWRITE_REASON)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=IFEVAL_CONFIG,
                upstream_name=IFEVAL_CONFIG,
                subset=None,
                build_path=BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family=FAMILY,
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
                version="2",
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
                build_path=BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family=FAMILY,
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
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=CITATION_CONFIG,
                upstream_name=CITATION_CONFIG,
                subset=None,
                build_path=BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family=FAMILY,
                tags=("agentic", "instruction-following"),
                notes=(
                    "Answers cite the document parts the source requires, and the prompt discloses every "
                    "required marker. verifyit's citation mode accepts every documented marker carrying the "
                    "same part and fails closed on a required part no marker cites, a part the document does "
                    "not offer, and a citation-shaped token outside the accepted set."
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-citation",
                source=tasktrove_source(CITATION_CONFIG),
                convert=TaskTroveConverter(CITATION_CONFIG, convert_citation),
                version="2",
                intended_use=IntendedUse.TRAIN,
                rubric=CITATION_RUBRIC,
                controls=Controls(),
            ),
        ),
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=FREEFORM_CONFIG,
                upstream_name=FREEFORM_CONFIG,
                subset=None,
                build_path=BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family=FAMILY,
                tags=("agentic", "instruction-following"),
                notes=(
                    "Freeform-formatting tasks are graded in process by verifyit's format_regex mode. "
                    "The source's generated verifier required a hidden match count above the number of "
                    "format regexes and several regexes rejected formatting the prompt itself shows; "
                    "conversion repairs those patterns and requires one matching line."
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-freeform",
                source=tasktrove_source(FREEFORM_CONFIG),
                convert=TaskTroveConverter(FREEFORM_CONFIG, convert_freeform),
                version="1",
                intended_use=IntendedUse.TRAIN,
                rubric=FREEFORM_RUBRIC,
                controls=Controls(),
            ),
        ),
    ]
