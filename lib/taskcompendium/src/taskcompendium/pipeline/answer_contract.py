# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that a task's declared answer format agrees with the format its own text asks for.

A task whose conversation demands ``\\boxed{}``, a JSON object, a decorated option-letter
marker, a fenced code block, or a list states its own answer contract. Declaring ``PlainText``
for such a task makes the runtime append "Give your answer as plain text." beside the source's
own requirement, so the model receives two contradictory instructions while the grader reads
only one format. A list is the exception: a plain reply can be a list, so it conflicts with
nothing. ``StatedFormat`` declares that the source's own text owns the contract; a concrete
``Boxed`` or JSON declaration must agree with the same demand.
"""

import re
from types import MappingProxyType

from taskcompendium.models import (
    BaseAnswerFormat,
    Boxed,
    JsonAnswer,
    JsonValueAnswer,
    PlainText,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import CheckResult, CheckStatus
from taskcompendium.submission import submission_instruction, visible_format

ANSWER_CONTRACT_CHECK_NAME = "answer_contract"

_ANSWER_MARKER = r"(?i:answer|response|solution|result|value|output)"
_BOXED_DEMAND = re.compile(
    rf"{_ANSWER_MARKER}[^.\n]{{0,40}}\\box(?:ed|\{{)" r"|\\box(?:ed)?\{\s*(?:\.{2,}|\\?ldots|\\?dots)?\s*\}"
)
"""A demand for a boxed answer, not any mention of a box. An answer word within the same
sentence as the box marks a demand, as does an empty template: a quoted boxed expression or a
box in a sentence with no answer word states none."""
_JSON_DEMAND = re.compile(
    r"answer (?:as|in|with) (?:a |an |one )?(?:json|json object|json value)"
    r"|respond with (?:a |an |one )?json|reply with (?:a |an |one )?json"
    r"|a(?: valid)? json object (?:with|containing)"
    r"|wrapped in (?:a |an |one )?json format|wrap [^.\n]{0,32}in (?:a |an |one )?json format",
    re.IGNORECASE,
)
"""Phrasings that make JSON the reply. A generic formatting heading ("Response format: yes
or no") or a mention of JSON in another role ("is this valid JSON?") does not demand a JSON
answer, so no heading or bare "json" token matches: a false demand rejects a good row."""
_LETTER_END = r"(?=\s*(?:$|\r?\n|[)\]}>*`_%+/]|\.\s*(?:[0-9]|$)))"
"""What may follow a demanded option letter: the reply's end, a line break, a closing or
punctuating delimiter, or a period before a numeral or the end. A period before a word is a
name's initial ("M. Roshdy"), and any other word character is a one-letter word or label
("A tonsillectomy", "I do agree"), not an option."""
_LETTER = r"[A-Z](?![A-Za-z])"
_LETTER_MARKER_DEMAND = re.compile(
    rf"(?i:answer)\s*:\s*(?:\\boxed\{{)?\s*{_LETTER}(?:\s*/\s*{_LETTER})*\s*\}}?{_LETTER_END}"
    rf"|(?i:answer)\s*:\s*[`*_\\<{{(\[]?\s*{_LETTER}\s*[`*_\\>}})\]]?{_LETTER_END}"
    rf"|(?i:answer) is \[?\s*{_LETTER}\s*\]?{_LETTER_END}"
    rf"|(?i:answer) choice\s*:?\s*\{{?\s*{_LETTER}\s*\}}?{_LETTER_END}"
    rf"|(?i:correct|chosen|selected)\s+(?i:option|answer)\s*(?::|=|->)\s*[<\{{(\[]?\s*{_LETTER}\s*[>\]}})]?{_LETTER_END}"
    rf"|(?i:option) selected\s*:\s*{_LETTER}{_LETTER_END}"
    rf"|<(?i:Answer):\s*{_LETTER}\s*>"
    rf"|<<\s*{_LETTER}\s*>>"
    rf"|\[\[\s*{_LETTER}(?:\s*,\s*{_LETTER})*\s*\]\]"
    r"|(?i:option|answer) identifier"
    r"|single angle brackets:?\s*<X>"
    r"|put your final answer.*inside .*angle brackets"
    r"|enclosed in single angle brackets"
)
"""A demand for an option letter, not a word after "answer". The letter token is an uppercase
``[A-Z]`` that stops before another letter, so "the answer is True" names no option, and it must
be followed by a delimiter or the line's end, so "ANSWER: A tonsillectomy" and "answer: M.
Roshdy" name a word and a name. The token itself stays case-sensitive so a lowercase label
after "answer" does not widen what counts as a marker."""
_FENCED_CODE_DEMAND = re.compile(
    r"wrap (?:the|your|it in a|code|solution|program)[^.\n]{0,32}(?:```|fenced|code block)"
    r"|(?:return|submit|provide|place|put).{0,24}(?:final answer|answer|solution|code|program).{0,40}"
    r"(?:in|inside|within|as) (?:a |an |one )?(?:fenced )?code block"
    r"|in a fenced code block|inside a code fence"
    r"|respond with (?:a |an |one )?(?:fenced )?(?:code block|fence)",
    re.IGNORECASE,
)
_LIST_DEMAND = re.compile(
    r"answer (?:as|in) (?:a |an )?(?:ordered |unordered |numbered |bulleted )?(?:list|comma-separated list)"
    r"|as (?:a |an )?comma-separated list"
    r"|respond with (?:a |an )?(?:ordered |unordered |numbered |bulleted )?list",
    re.IGNORECASE,
)
_TAG_DEMAND = re.compile(
    r"</?(?:final_answer|answer|solution)>"
    r"|inside (?:xml-style )?tags? like `(?:<[^`]*>)`"
    r"|put your (?:final answer|answer) inside (?:xml-style )?tags",
    re.IGNORECASE,
)

_BOXED_FAMILY = "boxed"
_JSON_FAMILY = "json"
_LIST_FAMILY = "list"

_DEMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (_BOXED_FAMILY, _BOXED_DEMAND),
    (_JSON_FAMILY, _JSON_DEMAND),
    ("letter_marker", _LETTER_MARKER_DEMAND),
    ("fenced_code", _FENCED_CODE_DEMAND),
    (_LIST_FAMILY, _LIST_DEMAND),
    ("tag", _TAG_DEMAND),
)
"""Format families a prompt can name, with high-precision patterns that detect the demand.

Precision matters more than recall: a false demand rejects a good row at admission, while a
missed demand leaves a convertible row for the source's next recipe revision to repair.
"""


_CLAUSE_BOUNDARY = re.compile(r"[.;:!?\n]")
_NEGATION = re.compile(
    r"\b(?:do not|don't|does not|doesn't|do n't|must not|mustn't|should not|shouldn't|never|avoid|without|no need)\b",
    re.IGNORECASE,
)
"""A cue that the clause states what not to do. It is read in the clause before the match, so
"Reply with the number only. Do not use \boxed{}." states no boxed demand."""


def _states_affirmatively(pattern: re.Pattern[str], text: str) -> bool:
    """Whether ``text`` states a demand for ``pattern`` outside a negated clause."""
    for match in pattern.finditer(text):
        boundary = 0
        for delimiter in _CLAUSE_BOUNDARY.finditer(text, 0, match.start()):
            boundary = delimiter.end()
        if _NEGATION.search(text, boundary, match.start()) is None:
            return True
    return False


def demanded_formats(task: TaskSpec) -> tuple[str, ...]:
    """The format families the task's own conversation text asks the solver to use.

    The runtime appends its instruction beside the final user turn, so the scan reads the
    system prompt and that turn. A demand in an earlier turn is not beside the appended
    text and cannot contradict it.
    """
    parts = [event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "system"]
    final_user = next(
        (event for event in reversed(task.context.events) if isinstance(event, TextMessage) and event.role == "user"),
        None,
    )
    if final_user is not None:
        parts.append(final_user.content)
    text = "\n".join(parts)
    return tuple(name for name, pattern in _DEMAND_PATTERNS if _states_affirmatively(pattern, text))


_AGREEING_FORMATS = MappingProxyType(
    {
        Boxed: (_BOXED_FAMILY,),
        JsonAnswer: (_JSON_FAMILY,),
        JsonValueAnswer: (_JSON_FAMILY,),
    }
)


def _agreeing_families(answer_format: BaseAnswerFormat) -> tuple[str, ...]:
    """The demand families the declared format satisfies, including a subclass's."""
    for format_type, families in _AGREEING_FORMATS.items():
        if isinstance(answer_format, format_type):
            return families
    return ()


def answer_contract_check(task: TaskSpec) -> CheckResult:
    """Require the declared answer format to agree with the format the task text demands.

    The check reads the format the runtime presents, so an ejection-wrapped submission counts
    as the format it shows. A declared format that offers no competing instruction passes —
    ``StatedFormat``, a native action, and a ``PlainText`` whose converter-written instruction
    replaces the generic one — as does one whose family the demanded format names: a concrete
    format satisfies the family it names, even beside other families, and plain text satisfies
    a list. A bare ``PlainText`` fails any demand it cannot satisfy, because the runtime
    appends "Give your answer as plain text." beside the source's requirement.
    """
    answer_format = visible_format(task.answer_format)
    if isinstance(answer_format, StatedFormat):
        return CheckResult(
            check=ANSWER_CONTRACT_CHECK_NAME, status=CheckStatus.PASS, detail="The source text owns the answer contract"
        )
    if isinstance(answer_format, PlainText) and answer_format.instruction is not None:
        return CheckResult(
            check=ANSWER_CONTRACT_CHECK_NAME,
            status=CheckStatus.PASS,
            detail="The converter's instruction owns the answer contract",
        )
    if submission_instruction(task.answer_format) == "":
        return CheckResult(
            check=ANSWER_CONTRACT_CHECK_NAME,
            status=CheckStatus.PASS,
            detail="The declared format appends no instruction",
        )
    demands = demanded_formats(task)
    if not demands:
        return CheckResult(
            check=ANSWER_CONTRACT_CHECK_NAME, status=CheckStatus.PASS, detail="No format demand in the task text"
        )
    if isinstance(answer_format, PlainText):
        # A plain reply can be a comma-separated list, so the appended plain-text
        # instruction cannot contradict a list demand.
        demands = tuple(demand for demand in demands if demand != _LIST_FAMILY)
        if not demands:
            return CheckResult(
                check=ANSWER_CONTRACT_CHECK_NAME,
                status=CheckStatus.PASS,
                detail="A plain reply can satisfy the demanded list",
            )
    accepted = _agreeing_families(answer_format)
    if any(demand in accepted for demand in demands):
        return CheckResult(
            check=ANSWER_CONTRACT_CHECK_NAME,
            status=CheckStatus.PASS,
            detail=f"The declared format agrees with the demanded {', '.join(demands)}",
        )
    return CheckResult(
        check=ANSWER_CONTRACT_CHECK_NAME,
        status=CheckStatus.FAIL,
        detail=(
            f"The task text demands {', '.join(demands)} while the declared "
            f"{type(answer_format).__name__} answer format appends a conflicting instruction; "
            "declare StatedFormat when the source text owns the answer contract"
        ),
    )
