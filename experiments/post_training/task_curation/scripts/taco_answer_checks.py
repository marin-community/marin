# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find taco tasks whose grader can fail a correct program, and add them to a Big Mochi drop list.

Every taco task grades by comparing the program's output token by token with one stored output per
hidden test. Two kinds of task can fail a correct program under that grader, and a third can pass a wrong one:

- multi-answer: the prompt, or the original statement in the oracle's ``instruction.md``, accepts
  more than one correct output ("print any", "in any order", "if there are multiple solutions").
- sample mismatch: a prompt example's output differs from the expected output of the hidden test
  with the same input, so a program that reproduces the prompt's example fails that test.
- few hidden tests: with fewer than ``MIN_HIDDEN_TESTS`` hidden tests, a wrong program can match them all.

Usage:
    python -m experiments.post_training.task_curation.scripts.taco_answer_checks \
        --release tasks.parquet --base drops.parquet --out drops.parquet
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

import pyarrow as pa
import pyarrow.parquet as pq
from shellbox.image import TaskResource
from taskcompendium.identity import stored_task_digest
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.runtime.resources import resource_bytes

MULTI_ANSWER_PATTERNS = {
    "print_any": re.compile(
        r"\b(print|output|return|display|write|report|find|construct|give)\s+(out\s+)?any\s+(one\s+)?"
        r"(of\s+(them|these|those|the\s+\w+)|valid|such|correct|possible|suitable|optimal|appropriate|acceptable|"
        r"permutation|array|string|sequence|pair|answer|solution|triple|set|tree|graph|matrix|path|way|cell|point|"
        r"subset|arrangement|assignment|configuration|coloring|order|\w+\s+that)",
        re.I,
    ),
    "any_of_them": re.compile(
        r"\b(print|output|return|answers?|solutions?|choose|select)\b[^.\n]{0,80}\bany\s+(one\s+)?of\s+them\b", re.I
    ),
    "multiple_answers": re.compile(
        r"\b(multiple|several|many|more than one|different)\s+"
        r"(possible\s+|valid\s+|correct\s+|optimal\s+|acceptable\s+)?"
        r"(answers|solutions|outputs|valid outputs|correct outputs)\b(?![^.\n]{0,30}\b(count|number|modulo))",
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
        r"\bany\b[^.\n]{0,40}\b(may|can)\s+be\s+(printed|returned|output|given|chosen|reported)",
        re.I,
    ),
    "accepted": re.compile(
        r"\bany\b[^.\n]{0,60}\b(is|are|will\s+be)\s+(acceptable|accepted|considered\s+correct)", re.I
    ),
}
CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
CASE_PATH = re.compile(r"cases/(input|output)_(\d+)\.txt")
# Characters before a code block that may carry its "Input" or "Output" label.
LABEL_WINDOW = 120
# Rollout review found wrong programs passing tasks with one to four hidden tests.
MIN_HIDDEN_TESTS = 5
# Characters of each input and output quoted in a sample-mismatch detail.
DETAIL_WIDTH = 80
TACO_FAMILY = "taco"
EVIDENCE = "PR #13234 rollout review; scripts/taco_answer_checks.py"


class DropReason(StrEnum):
    MULTI_ANSWER = "multi_answer_token_compare"
    SAMPLE_MISMATCH = "sample_output_mismatch"
    FEW_HIDDEN_TESTS = "few_hidden_tests"


@dataclass(frozen=True)
class SampleMismatch:
    input: str
    prompt_output: str
    hidden_outputs: tuple[str, ...]


@dataclass(frozen=True)
class TacoDrop:
    task_id: str
    task_spec: str
    reason: DropReason
    detail: str


def _normalize(text: str) -> str:
    return " ".join(text.split())


def multi_answer_patterns(text: str) -> tuple[str, ...]:
    """Names of the multi-answer patterns that match the text."""
    return tuple(name for name, pattern in MULTI_ANSWER_PATTERNS.items() if pattern.search(text))


def sample_pairs(prompt: str) -> list[tuple[str, str]]:
    """Whitespace-normalized (input, output) examples: an Input-labelled block followed by an Output-labelled one."""
    labelled: list[tuple[str | None, str]] = []
    end = 0
    for match in CODE_BLOCK.finditer(prompt):
        before = prompt[end : match.start()][-LABEL_WINDOW:].lower()
        end = match.end()
        if "input" in before and "output" not in before.rsplit("input", 1)[-1]:
            label = "input"
        elif "output" in before:
            label = "output"
        else:
            label = None
        labelled.append((label, _normalize(match[1])))
    return [
        (block, following)
        for (label, block), (next_label, following) in pairwise(labelled)
        if label == "input" and next_label == "output" and block
    ]


def sample_mismatches(prompt: str, hidden: Mapping[str, set[str]]) -> list[SampleMismatch]:
    """Prompt examples whose output differs from every hidden test with the same normalized input."""
    return [
        SampleMismatch(sample_input, sample_output, tuple(sorted(hidden[sample_input])))
        for sample_input, sample_output in sample_pairs(prompt)
        if sample_input in hidden and sample_output not in hidden[sample_input]
    ]


def _file_text(resource: TaskResource) -> str:
    return resource_bytes(resource).decode(errors="replace")


def hidden_cases(task: TaskSpec) -> dict[str, set[str]]:
    """Normalized hidden-test input mapped to its expected outputs."""
    cases: dict[str, dict[str, str]] = defaultdict(dict)
    for resource in task.resources.verifier:
        match = CASE_PATH.fullmatch(resource.path)
        if match:
            cases[match[2]][match[1]] = _normalize(_file_text(resource))
    outputs: dict[str, set[str]] = defaultdict(set)
    for case in cases.values():
        outputs[case["input"]].add(case["output"])
    return dict(outputs)


def _prompt(task: TaskSpec) -> str:
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


def _original_statement(task: TaskSpec) -> str:
    return "".join(_file_text(resource) for resource in task.resources.oracle if resource.path == "instruction.md")


def taco_drops(task_specs: Iterable[str]) -> list[TacoDrop]:
    """Drops for taco tasks a token-compare grader can misgrade, each with the first reason that applies."""
    drops = []
    for task_spec in task_specs:
        task = TaskSpec.model_validate_json(task_spec)
        prompt = _prompt(task)
        patterns = multi_answer_patterns(prompt + "\n" + _original_statement(task))
        if patterns:
            detail = f"prompt allows more than one correct output ({', '.join(patterns)}); grader compares tokens"
            drops.append(TacoDrop(task.id, task_spec, DropReason.MULTI_ANSWER, detail))
            continue
        mismatches = sample_mismatches(prompt, hidden_cases(task))
        if mismatches:
            first = mismatches[0]
            detail = (
                f"{len(mismatches)} prompt example(s) disagree with the hidden test; "
                f"input {first.input[:DETAIL_WIDTH]!r}: prompt {first.prompt_output[:DETAIL_WIDTH]!r}, "
                f"hidden {first.hidden_outputs[0][:DETAIL_WIDTH]!r}"
            )
            drops.append(TacoDrop(task.id, task_spec, DropReason.SAMPLE_MISMATCH, detail))
            continue
        tests = sum(
            1 for resource in task.resources.verifier if (m := CASE_PATH.fullmatch(resource.path)) and m[1] == "input"
        )
        if tests < MIN_HIDDEN_TESTS:
            detail = f"{tests} hidden test(s); a wrong program can pass them all"
            drops.append(TacoDrop(task.id, task_spec, DropReason.FEW_HIDDEN_TESTS, detail))
    return drops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", required=True, help="taco tasks.parquet")
    parser.add_argument("--base", required=True, help="drop list to extend")
    parser.add_argument("--out", required=True, help="new drops.parquet")
    args = parser.parse_args()

    base = pq.read_table(args.base)
    rows = base.to_pylist()
    dropped = {row["task_id"] for row in rows}
    release = pq.read_table(args.release, columns=["task_spec"]).column("task_spec").to_pylist()
    drops = taco_drops(release)
    added = [
        {
            "task_spec": drop.task_spec,
            "task_id": drop.task_id,
            "family": TACO_FAMILY,
            "reason": str(drop.reason),
            "detail": drop.detail,
            "evidence": EVIDENCE,
            "task_digest": stored_task_digest(drop.task_spec),
        }
        for drop in drops
        if drop.task_id not in dropped
    ]
    pq.write_table(pa.Table.from_pylist(rows + added, schema=base.schema), args.out, compression="zstd")
    print(
        json.dumps(
            {
                "flagged": Counter(str(d.reason) for d in drops),
                "already_dropped": len(drops) - len(added),
                "added": Counter(row["reason"] for row in added),
                "rows": len(rows) + len(added),
            }
        )
    )


if __name__ == "__main__":
    main()
