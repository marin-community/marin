# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove logic puzzles with one reference answer, graded in process by verifyit.

``tests/gold.json`` holds the reference and its answer type. Ordered lists are compared item by
item, numbers and coordinates with the symbolic math comparator, and other answers as text.
"""

import json
import re
from collections import Counter

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, source_defect, unsupported
from taskcompendium.convert.delivery import replace_phrases, rewritten_task
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow
from verifyit.spec import ExactSpec, MathSpec, MathType, Spec

from experiments.post_training.task_curation.datasets.tasktrove.archives import (
    ANSWER_FILE_DELIVERY,
    TaskTroveConverter,
    tasktrove_source,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import archive_file
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PUZZLES_CONFIG = "laion__all-puzzles-v2"

ANSWER_TYPES = frozenset({"choice", "exact", "ordered_list", "number", "coords"})
MATH_ANSWER_TYPES = frozenset({"number", "coords"})
REWRITE_REASON = "Adapt the puzzle's answer-file delivery to the assistant response"

SORT_REQUEST = re.compile(r"sort these words in (ascending|descending) order[^:]*:\s*([^\n]+)", re.IGNORECASE)
"""The alphabetical-sorting request; the archive's gold key can disagree with the requested direction."""

RUBRIC = """
Identify the actual puzzle, givens, requested result, and answer format. Reject absent diagrams or inputs rather than
guessing them. Difficult reasoning alone is not a defect.

Solve enough of the puzzle to check the hidden key, including order direction, case-sensitive ASCII/Unicode sorting,
rounding, coordinate axes, units, and indexing conventions.

Ordered-list scoring preserves order but normalizes case and whitespace. Number and coordinate answers use the
symbolic math checker, not an invented tolerance.

Flag ambiguous puzzles or multiple valid solutions that the single reference cannot represent. The reference grading
successfully does not certify its mathematical correctness.
"""


def puzzle_spec(expected: str, answer_type: str) -> Spec:
    if answer_type in MATH_ANSWER_TYPES:
        return MathSpec(expected=expected, math_type=MathType.SCALAR)
    if answer_type == "ordered_list":
        return ExactSpec(expected=tuple(item.strip() for item in expected.split(",") if item.strip()))
    return ExactSpec(expected=(expected,))


def sort_direction_gold(instruction: str, gold: str) -> str | None:
    """The word list sorted in the direction the instruction requests, when the shipped gold disagrees.

    The v2 archive generator writes the ascending list regardless of the requested direction, so every
    "descending" Alphabetical_sorting puzzle grades its correct answer 0 (#12722). Recompute the gold
    from the instruction's word list and keep it only when it is the same word set in a different
    order: a genuine content mismatch stays a reviewed defect rather than a silently rewritten key.
    """
    match = SORT_REQUEST.search(instruction)
    if match is None:
        return None
    words = [item.strip() for item in match.group(2).split(",") if item.strip()]
    requested = [item.strip() for item in gold.split(",") if item.strip()]
    if not words or Counter(word.casefold() for word in words) != Counter(item.casefold() for item in requested):
        return None
    regenerated = sorted(words, reverse=match.group(1) == "descending")
    return None if regenerated == requested else ", ".join(regenerated)


def convert_puzzle(row: RawRow, _context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, gold = row.data["instruction"], archive_file(row.data, "tests/gold.json")
    if not instruction.strip() or gold is None:
        return source_defect("missing_input", "Instruction and tests/gold.json are required")
    try:
        data = json.loads(gold)
        expected, answer_type = data["gold"], data["answer_type"]
        if not isinstance(expected, str) or not expected.strip() or answer_type not in ANSWER_TYPES:
            raise ValueError("Puzzle reference must contain a nonempty answer and supported answer type")
    except (ValueError, KeyError, TypeError) as error:
        return unsupported("invalid_puzzle_key", str(error))
    regenerated = sort_direction_gold(instruction, expected) if answer_type == "ordered_list" else None
    if regenerated is not None:
        expected = regenerated
    task = answer_task(
        row, prompt=replace_phrases(instruction, ANSWER_FILE_DELIVERY), spec=puzzle_spec(expected, answer_type)
    )
    puzzle_type = str(data.get("ptype", "")).strip().lower().replace("_", "-") or "unknown"
    task = task.model_copy(update={"tags": ("puzzle", "laion", puzzle_type)})
    return rewritten_task(task, original=instruction, reason=REWRITE_REASON)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=PUZZLES_CONFIG,
                upstream_name=PUZZLES_CONFIG,
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="math-answer",
                tags=("agentic", "multi-turn"),
                notes=(
                    "Numeric compare on real puzzles. Gold lives in /tests, which the harness must hide; "
                    "fine under the new grader. v3 regenerates Alphabetical_sorting golds in the requested "
                    "direction; the v2 gold key is ascending regardless of direction (#12722)."
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-puzzles",
                source=tasktrove_source(PUZZLES_CONFIG),
                convert=TaskTroveConverter(PUZZLES_CONFIG, convert_puzzle),
                version="3",
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(golden=reference_reply),
            ),
        )
    ]
