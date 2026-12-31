# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check Taco prompts against the output comparison for each hidden case.

The grader compares each submission with one reference output. It can allow numeric error.
A prompt that permits other answers, letter cases or output orders can require a special judge.
The converter checks examples against matching hidden inputs and requires at least five cases.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from verifyit.modes.extract import collapse_whitespace
from verifyit.modes.grade_stdio import grade_stdio_candidate
from verifyit.spec import StdioSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus, Rejected
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_cases import StdioCase

# Wrong taco programs were seen passing tasks with one to four hidden cases.
MIN_HIDDEN_CASES = 5
# Characters before a code block that may carry its "Input" or "Output" label.
LABEL_WINDOW = 120
# Characters of each input and output quoted in a sample-mismatch detail.
DETAIL_WIDTH = 80

# Limit the gap between an output verb and its qualifier, or between words in a shorter clause.
_OUTPUT_SPAN = r"{0,80}"
_CLAUSE_GAP = r".{0,40}"
_OUTPUT_VERB = r"\b(?:print|output|return|display|write|report|give|list)\b"
# A negation applies to the verb in its own clause ("cannot find any", "do not print any").
_NEGATED = re.compile(r"\b(?:not|never|cannot|impossible|\w+n't)\s+(?:\w+\s+){0,2}$", re.I)
_OUTPUT_CHOICE = re.compile(
    rf"(?:{_OUTPUT_VERB}|^(?:find|construct)|\b(?:task is to|but to|must|should|can|may|help \w+) (?:find|construct))"
    r"\s+(?:out\s+)?(?:any\b(?!\s+(?:number (?:of|in the form of)|extra|empty|leading|trailing)\b)"
    r"|one (?:valid|possible)\b)"
    r"|\b(?:choose|select) any (?:one )?of them\b"
    rf"|{_OUTPUT_VERB}.{_OUTPUT_SPAN}\bone of the (?:possible|valid)\b",
    re.I,
)
_LETTER_CASE = re.compile(
    rf"(?:{_OUTPUT_VERB}|\b(?:outputs|answers?|response|printed|outputted|produce)\b)"
    rf"(?:(?!\b(?:until|input)\b).){_OUTPUT_SPAN}"
    r"\b(?:any (?:letter )?cas(?:e|ing)|case[- ]insensitive|uppercase or lowercase|lowercase or uppercase|"
    r"any combination of uppercase and lowercase)\b"
    r"|\b(?:can|may) use (?:any (?:letter )?case|either upper or lower case for the (?:output|response))\b"
    r"|\bcase of the output(?: letters)? (?:is not significant|does not matter)\b",
    re.I,
)
_MANY = r"(?<!\bhow\s)\b(?:multiple|several|many|more\s+than\s+one|different)\s+"
_QUALIFIED_ANSWERS = (
    r"(?:(?:possible|valid|correct|optimal|acceptable)\s+){0,2}"
    r"(?:answers|solutions|outputs)\b(?![^.\n]{0,30}\b(?:count|number|modulo))"
)
_MULTIPLE_ANSWERS = re.compile(
    r"\b(?:there\s+(?:are|is|may\s+be|can\s+be|might\s+be|could\s+be|exist)|if|when|in\s+cases?\s+of|"
    r"(?:can|may|could|might)\s+have|one\s+of(?:\s+possibly)?)\s+"
    + _MANY
    + _QUALIFIED_ANSWERS
    + "|"
    + _MANY
    + _QUALIFIED_ANSWERS
    + r"\s+(?:(?:may|can|might|could)\s+)?(?:exist|be\s+possible|are\s+possible)",
    re.I,
)
# A tie rule or a fixed literal can specify one output even if several solutions exist.
_CANONICAL_ANSWER = re.compile(
    r"\b(?:print|output|return|report|choose|select|be)\s+the\s+(?:\w+\s+){0,2}?(?:that\s+is\s+|with\s+the\s+)?"
    r"(?:lexicographically\s+)?(?:smallest|largest|minimum|maximum|minimal|maximal|earliest|latest|first|last|"
    r"leftmost|rightmost|lowest|highest|shortest|longest)\b"
    r"|\b(?:print|output|return)\s+[\"'`\N{LEFT DOUBLE QUOTATION MARK}]",
    re.I,
)
_OUTPUT_ORDER = re.compile(
    rf"(?:{_OUTPUT_VERB}|\b(?:printed|listed|returned|answers?|results)\b).{_OUTPUT_SPAN}\b(?:any|arbitrary) order\b"
    rf"|\border\b{_CLAUSE_GAP}\b(?:can|may) be arbitrary\b"
    rf"|\b(?:output order|order\b{_CLAUSE_GAP}\b(?:output|printed|answers?))\b"
    r".{0,20}(?:is arbitrary|does not matter)\b",
    re.I,
)
_INPUT_ORDER = re.compile(
    r"\b(?:provided|appears?|input|read|arrang\w*|rearrang\w*|permut\w*|publish\w*|shuffl\w*|consists? of)\b"
    rf"{_CLAUSE_GAP}\b(?:any|arbitrary) order\b",
    re.I,
)
_ACCEPTED = re.compile(
    r"\bany\b[^(),;.]{0,60}\b(?:(?:will|would|should) suffice|(?:may|can) be (?:printed|returned|output|given|reported)"
    r"|(?:is|are|will be) (?:an? )?(?:acceptable|accepted))\b"
    rf"|\bany (?:valid |correct )?(?:answer|solution|output)\b{_CLAUSE_GAP}\bconsidered correct\b",
    re.I,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CODE_BLOCK = re.compile(r"^([ \t]*)```(?!markdown\b)[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)
_SAMPLE_LABEL = re.compile(r"\b(input|output)(?: for (?:the )?sample input)?\b")
_INLINE_SAMPLE = re.compile(
    r"\s*(?:sample )?input(?: *#?\d+)?:?[ \t]*\n(.*?)\n[ \t]*(?:sample )?output(?: *#?\d+)?:?[ \t]*\n(.*)",
    re.I | re.S,
)


@dataclass(frozen=True)
class SampleMismatch:
    input: str
    prompt_output: str
    hidden_outputs: tuple[str, ...]


def multi_answer_rejection(instruction: str) -> Rejected | None:
    """Defer a prompt that explicitly permits alternatives to the stored output."""
    prose = _CODE_BLOCK.sub("\n", instruction)
    for sentence in _SENTENCE_END.split(prose):
        if _allows_many_outputs(sentence):
            return Rejected(
                ConvertStatus.MULTI_ANSWER,
                f"prompt allows several outputs: {sentence.strip()[:DETAIL_WIDTH]}",
            )
    return None


def _allows_many_outputs(sentence: str) -> bool:
    for match in _OUTPUT_CHOICE.finditer(sentence):
        if not _NEGATED.search(sentence[: match.start()]):
            return True
    if _LETTER_CASE.search(sentence) or _ACCEPTED.search(sentence):
        return True
    if _OUTPUT_ORDER.search(sentence) and not _INPUT_ORDER.search(sentence):
        return True
    return bool(_MULTIPLE_ANSWERS.search(sentence) and not _CANONICAL_ANSWER.search(sentence))


def sample_pairs(prompt: str) -> list[tuple[str, str]]:
    """Read input and output labels inside one fence or before two consecutive fences."""
    pairs = []
    pending = None
    end = 0
    prompt = prompt.replace("\r\n", "\n")
    for match in _CODE_BLOCK.finditer(prompt):
        before = prompt[end : match.start()][-LABEL_WINDOW:]
        labels = _SAMPLE_LABEL.findall(before.lower().replace("_", " "))
        label = labels[-1] if labels else None
        end = match.end()
        # Remove the indentation of the opening fence from Markdown list examples.
        indent, block = match.groups()
        if indent:
            block = "\n".join(line.removeprefix(indent) for line in block.split("\n"))
        inline = _INLINE_SAMPLE.fullmatch(block)
        if inline:
            pairs.append((inline[1], inline[2]))
            pending = None
        elif label == "input" and block.strip():
            pending = block
        else:
            if pending is not None and label == "output":
                pairs.append((pending, block))
            pending = None
    return pairs


def _stdin_key(text: str) -> str:
    """Ignore the line ending before the closing fence. Keep spaces and empty lines."""
    return text.replace("\r\n", "\n").removesuffix("\n")


def sample_mismatches(prompt: str, cases: list[StdioCase], spec: StdioSpec) -> list[SampleMismatch]:
    """Prompt examples whose output the grader rejects for a matching hidden input."""
    hidden: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        hidden[_stdin_key(case.input.decode(errors="replace"))].append(case.output.decode(errors="replace"))
    mismatches = []
    for sample_input, sample_output in sample_pairs(prompt):
        key = _stdin_key(sample_input)
        rejecting = tuple(
            output for output in hidden.get(key, ()) if grade_stdio_candidate(spec, sample_output, output).reward == 0.0
        )
        if rejecting:
            mismatches.append(
                SampleMismatch(
                    key,
                    collapse_whitespace(sample_output),
                    tuple(map(collapse_whitespace, rejecting)),
                )
            )
    return mismatches


def answer_check_rejection(instruction: str, cases: list[StdioCase], spec: StdioSpec) -> Rejected | None:
    """Check the output choices, samples and hidden case count for a Taco task."""
    rejection = multi_answer_rejection(instruction)
    if rejection is not None:
        return rejection
    mismatches = sample_mismatches(instruction, cases, spec)
    if mismatches:
        first = mismatches[0]
        return Rejected(
            ConvertStatus.SAMPLE_MISMATCH,
            f"{len(mismatches)} prompt example(s) disagree with the hidden case; "
            f"input {first.input[:DETAIL_WIDTH]!r}: prompt {first.prompt_output[:DETAIL_WIDTH]!r}, "
            f"hidden {first.hidden_outputs[0][:DETAIL_WIDTH]!r}",
        )
    if len(cases) < MIN_HIDDEN_CASES:
        return Rejected(ConvertStatus.TOO_FEW_CASES, f"{len(cases)} hidden case(s); a wrong program can pass them all")
    return None
