# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks that a stdio task compared against one stored output per case can grade its prompt soundly.

A ``stdio`` grader without a special judge accepts only the stored output of each hidden case. Three
kinds of task break that contract:

- multi-answer: the prompt accepts more than one correct output ("print any", "in any order"), so a
  correct program that prints a different valid answer scores 0.
- sample mismatch: a prompt example's output fails the grader against the hidden case with the same
  input, so a program that reproduces the prompt's example fails that case.
- too few cases: with fewer than ``MIN_HIDDEN_CASES`` hidden cases, a wrong program can pass them all.

The checks read the prompt the agent sees, so they run on the final, rewritten instruction.
"""

import re
import textwrap
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

from verifyit.modes.extract import collapse_whitespace
from verifyit.modes.grade_stdio import grade_stdio_candidate
from verifyit.spec import StdioSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus, Rejected

# Wrong taco programs were seen passing tasks with one to four hidden cases.
MIN_HIDDEN_CASES = 5
# Characters before a code block that may carry its "Input" or "Output" label.
LABEL_WINDOW = 120
# Characters of each input and output quoted in a sample-mismatch detail.
DETAIL_WIDTH = 80

_NOT_NEGATED = r"(?<!\bnot\s)(?<!\bcannot\s)(?<!n't\s)"
_MANY = r"(?<!\bhow\s)\b(?:multiple|several|many|more\s+than\s+one|different)\s+"
_QUALIFIED_ANSWERS = (
    r"(?:(?:possible|valid|correct|optimal|acceptable)\s+){0,2}"
    r"(?:answers|solutions|outputs)\b(?![^.\n]{0,30}\b(?:count|number|modulo))"
)
MULTI_ANSWER_PATTERNS = {
    "print_any": re.compile(
        _NOT_NEGATED + r"\b(print|output|return|display|write|report|find|construct|give)\s+(out\s+)?any\s+(one\s+)?"
        r"(of\s+(them|these|those|the\s+\w+)|valid|such|correct|possible|suitable|optimal|appropriate|acceptable|"
        r"permutation|array|string|sequence|pair|answer|solution|triple|set|tree|graph|matrix|path|way|cell|point|"
        r"subset|arrangement|assignment|configuration|coloring|order|\w+\s+that)",
        re.I,
    ),
    "any_of_them": re.compile(
        r"\b(print|output|return|answers?|solutions?|choose|select)\b[^.\n]{0,80}\bany\s+(one\s+)?of\s+them\b", re.I
    ),
    # "There are multiple answers" or "multiple answers may exist", not "submit multiple solutions".
    "multiple_answers": re.compile(
        r"\b(?:there\s+(?:are|is|may\s+be|can\s+be|might\s+be|could\s+be|exist)|if|when|in\s+cases?\s+of|"
        r"(?:can|may|could|might)\s+have|one\s+of(?:\s+possibly)?)\s+"
        + _MANY
        + _QUALIFIED_ANSWERS
        + "|"
        + _MANY
        + _QUALIFIED_ANSWERS
        + r"\s+(?:(?:may|can|might|could)\s+)?(?:exist|be\s+possible|are\s+possible)",
        re.I,
    ),
    "any_order_out": re.compile(
        r"\b(print|output|return|display|list|answers?|pairs|elements|numbers|values|results)\b[^.\n]{0,60}"
        r"\b(in\s+)?(any|arbitrary)\s+order\b",
        re.I,
    ),
    "order_arbitrary": re.compile(
        r"\border\b[^.\n]{0,40}\b(can|may|is)\s+be\s+arbitrary|\b(can|may)\s+be\s+(printed|output|returned|listed)\s+in\s+any\s+order",
        re.I,
    ),
    "suffice": re.compile(
        r"\bany\b[^.\n]{0,40}\b(will|would|should)\s+suffice|"
        r"\bany\b[^.\n]{0,40}\b(may|can)\s+be\s+(printed|returned|output|given|reported)",
        re.I,
    ),
    "accepted": re.compile(
        r"\bany\b[^.\n]{0,60}\b(is|are|will\s+be)\s+(acceptable|accepted|considered\s+correct)", re.I
    ),
}
_ORDER_PATTERNS = frozenset({"any_order_out", "order_arbitrary"})
# A tie-break or a fixed string that names the one output to print when several answers qualify.
_CANONICAL_ANSWER = re.compile(
    r"\b(?:print|output|return|report|choose|select|be)\s+the\s+(?:\w+\s+){0,2}?(?:that\s+is\s+|with\s+the\s+)?"
    r"(?:lexicographically\s+)?(?:smallest|largest|minimum|maximum|minimal|maximal|earliest|latest|first|last|"
    r"leftmost|rightmost|lowest|highest|shortest|longest)\b"
    r"|\b(?:print|output|return)\s+[\"'`\N{LEFT DOUBLE QUOTATION MARK}]",
    re.I,
)
_ANY = re.compile(r"\bany\b", re.I)
# "Any order" that describes how the input is given or how the task rearranges it, not the output.
_INPUT_ORDER = re.compile(
    r"\b(?:given|provided|appears?|input|read|arrang\w*|rearrang\w*|permut\w*|publish\w*|shuffl\w*|consists?\s+of)\b"
    r"[^.\n]{0,40}\b(?:any|arbitrary)\s+order\b",
    re.I,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_CASE_FILE = re.compile(r"(?:^|/)(input|output)_(\d+)\.txt")


@dataclass(frozen=True)
class StdioCase:
    input: str
    output: str


@dataclass(frozen=True)
class SampleMismatch:
    input: str
    prompt_output: str
    hidden_outputs: tuple[str, ...]


def _allows_many_outputs(pattern: str, sentence: str) -> bool:
    if _CANONICAL_ANSWER.search(sentence) and not _ANY.search(sentence):
        return False
    return not (pattern in _ORDER_PATTERNS and _INPUT_ORDER.search(sentence))


def multi_answer_patterns(text: str) -> tuple[str, ...]:
    """Names of the multi-answer patterns that match a sentence that leaves more than one correct output."""
    sentences = _SENTENCE_END.split(text)
    return tuple(
        name
        for name, pattern in MULTI_ANSWER_PATTERNS.items()
        if any(pattern.search(sentence) and _allows_many_outputs(name, sentence) for sentence in sentences)
    )


def sample_pairs(prompt: str) -> list[tuple[str, str]]:
    """Examples as (input, output): an Input-labelled code block directly followed by an Output-labelled one."""
    labelled: list[tuple[str | None, str]] = []
    end = 0
    for match in _CODE_BLOCK.finditer(prompt):
        before = prompt[end : match.start()][-LABEL_WINDOW:].lower()
        end = match.end()
        if "input" in before and "output" not in before.rsplit("input", 1)[-1]:
            label = "input"
        elif "output" in before:
            label = "output"
        else:
            label = None
        labelled.append((label, match[1]))
    return [
        (block, following)
        for (label, block), (next_label, following) in pairwise(labelled)
        if label == "input" and next_label == "output" and block.strip()
    ]


def _stdin_key(text: str) -> str:
    """Input with its lines and inner spaces kept, ignoring indentation shared by every line, trailing spaces
    and blank lines around it. Prompt examples are often indented inside their code block."""
    return "\n".join(line.rstrip() for line in textwrap.dedent(text).splitlines()).strip("\n")


def sample_mismatches(prompt: str, cases: list[StdioCase], spec: StdioSpec) -> list[SampleMismatch]:
    """Prompt examples whose output the grader rejects against a hidden case with the same input."""
    hidden: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        hidden[_stdin_key(case.input)].append(case.output)
    mismatches = []
    for sample_input, sample_output in sample_pairs(prompt):
        rejecting = tuple(
            output
            for output in hidden.get(_stdin_key(sample_input), ())
            if grade_stdio_candidate(spec, sample_output, output).reward == 0.0
        )
        if rejecting:
            mismatches.append(
                SampleMismatch(
                    collapse_whitespace(sample_input),
                    collapse_whitespace(sample_output),
                    tuple(map(collapse_whitespace, rejecting)),
                )
            )
    return mismatches


def _cases(files: Mapping[str, bytes]) -> list[StdioCase]:
    """Cases from ``input_<n>.txt`` / ``output_<n>.txt`` files, whatever directory holds them."""
    numbered: dict[str, dict[str, str]] = defaultdict(dict)
    for path, data in files.items():
        match = _CASE_FILE.search(path)
        if match:
            numbered[match[2]][match[1]] = data.decode(errors="replace")
    missing = sorted(number for number, case in numbered.items() if len(case) != 2)
    if missing:
        raise ValueError(f"cases {missing} lack an input or an output")
    return [StdioCase(case["input"], case["output"]) for case in numbered.values()]


def answer_check_rejection(instruction: str, files: Mapping[str, bytes], spec: StdioSpec) -> Rejected | None:
    """Reject a task whose single-output grader can fail a correct program or pass a wrong one.

    ``files`` holds the hidden cases as ``input_<n>.txt`` / ``output_<n>.txt`` files.
    """
    cases = _cases(files)
    patterns = multi_answer_patterns(instruction)
    if patterns:
        return Rejected(
            ConvertStatus.MULTI_ANSWER,
            f"prompt allows more than one correct output ({', '.join(patterns)}); grader compares one stored output",
        )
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
