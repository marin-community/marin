# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reasoning Gym puzzles from two sources, graded by pinned scorers with targeted repairs.

``reasoning_gym_generated`` generates entries with the pinned ``reasoning_gym`` wheel, the release
the grader packages pin, in ``GENERATOR_PARTS`` parts that workers generate in parallel; a sample
generates only its sampled rows. Its grader
(``reasoning_gym_grade.py``) regenerates each entry before scoring, so the scorer sees the generator's
Python values, and rows whose entry a fresh dataset does not reproduce are rejected. A recorded
wrong answer that earns full reward is also rejected.
``tasktrove-reasoning-gym`` uses ``ReasoningGymSpec`` to preserve fractional reward where applicable.
Both run with the grader packages (``GRADER_PACKAGES``), including Marin's repairs to pinned scorers.
Both also reject a row whose reference names a class that the repaired scorer scores 0, such as an
``Integral`` the generator left unevaluated, the ``family_relationships`` in-law and ``aiw``
colleagues rows, whose references reasoning-gym computes wrongly up to 0.1.25, a ``knight_swap``
row whose reference is "No" although the board the question shows has a swap, and the
``sentence_reordering``, ``power_function``, ``string_insertion``, ``string_manipulation`` and
``pool_matrix`` rows that ``entry_reference_defect`` describes.
"""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from pydantic import BaseModel, ValidationError
from reasoning_gym.games.knight_swap import KnightSwapLogic
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.delivery import replace_phrases, rewritten_task
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.grader import grader_config, verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
    ImportFailureKind,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
    Reply,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.modes.extract import extract_markdown_answer
from verifyit.modes.reasoning_gym_scorers import PYTHON_COMMENT, TASK_SOLVING_CLASSES
from verifyit.spec import DEFAULT_OUTPUT, ReasoningGymSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.reasoning_gym.answer_format import reasoning_gym_answer_format
from experiments.post_training.task_curation.datasets.tasktrove.archives import (
    ANSWER_FILE_DELIVERY,
    TaskTroveConverter,
    tasktrove_source,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
GENERATE = HERE / "generate.py"
# The grader packages (``datasets/environments.py``) pin this version, so the grader regenerates entries with
# the code that generated them.
GENERATOR_VERSION = "0.1.25"
GENERATOR_ARCHIVE = f"reasoning_gym-{GENERATOR_VERSION}-py3-none-any.whl"
GENERATOR_URL = (
    "https://files.pythonhosted.org/packages/42/21/"
    f"bb9f6d2f76424f8b516fe83f8026e52e466b0202341bb4ee7a9861e06277/{GENERATOR_ARCHIVE}"
)
GENERATOR_SHA256 = "7f17a3eddb13c015d7d4a755ed576a061df889faf9468bcc2cca334ebe9e0435"
GENERATOR_ERROR_BYTES = 8192
EXCLUDED_GENERATORS = (
    ("composite", "Orchestration constructor requires explicit component DatasetSpec configuration"),
    (
        "figlet_font",
        "Picks fonts by position in pyfiglet's font directory listing, whose order differs between the generating "
        "worker and the grader's environment",
    ),
)
PYTHON_HASH_SEED = 0
GENERATOR_PARTS = 32
"""Parts of the task registry generated on separate workers; the slowest task bounds each part."""
GENERATED_GRADE = grade_script(HERE / "reasoning_gym_grade.py", *shipped_files(HERE, GENERATE.name))

TASKTROVE_CONFIG = "laion__nemotron-gym-reasoning-gym-v2"
SCORER_TIMEOUT = 60.0
ANSWER_FILE_NOTE = f"\nThe runtime writes your final assistant response to {DEFAULT_OUTPUT}."
REWRITE_REASON = f"The grader reads the reply, which the runtime writes to {DEFAULT_OUTPUT}"
INVERTED_IN_LAW_RELATIONSHIPS = frozenset({"mother-in-law", "father-in-law"})
"""The only in-law relationships ``family_relationships`` generates up to 0.1.25."""

GENERATED_RUBRIC = """
Read the complete generated question and verify that every grid, rule, sequence, or example required to solve it is
present.

Independently check the hidden generated answer against the public problem where feasible; a passing score does not
establish correctness.

Check the reward against the task's answer; five scorer repairs use stricter acceptance than the pinned wheel.

Judge default generated difficulty and unusual puzzle formats on their actual content, without assuming they are
defects.

Check non-discrimination when a scorer accepts incorrect alternatives, and record concrete semantic mismatches.
"""

TASKTROVE_RUBRIC = """
The whole problem must be comprehensible and provide every grid, sequence, statement, or rule needed to answer it.
Procedural generation and unfamiliar puzzles are not defects by themselves.

Independently work out the answer where feasible; check that the reference actually follows the public problem.
Passing a reference through its scorer tests mechanics, not its truth.

Compare the public answer format with the named Reasoning Gym scorer. The grader preserves fractional
reward where applicable, repairs five scorer defects, and omits the source's substring fallback.

Flag multiple defensible answers when the named scorer rejects them, hidden assumptions, underspecified
transformations, or a hidden question different from the public problem.
"""


@contextmanager
def _generator_environment(wheel_path: StoragePath, python_hash_seed: int) -> Iterator[dict[str, str]]:
    """Unpack the generator wheel and yield the environment that puts it first on ``PYTHONPATH``."""
    with TemporaryDirectory() as directory:
        local_wheel = os.path.join(directory, GENERATOR_ARCHIVE)
        with wheel_path.open("rb") as source, open(local_wheel, "wb") as destination:
            shutil.copyfileobj(source, destination)
        packages = os.path.join(directory, "packages")
        with zipfile.ZipFile(local_wheel) as wheel:
            wheel.extractall(packages)
        yield {
            **os.environ,
            "PYTHONPATH": packages + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "MPLCONFIGDIR": directory,
            "PYTHONHASHSEED": str(python_hash_seed),
        }


def _generator_lines(arguments: list[str], environment: dict[str, str]) -> Iterator[str]:
    """Yield the output lines of ``generate.py``, raising with the end of its stderr when it fails."""
    with TemporaryFile(mode="w+b") as errors:
        process = subprocess.Popen(
            [sys.executable, str(GENERATE), *arguments],
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=environment,
        )
        try:
            assert process.stdout is not None
            yield from process.stdout
            if process.wait() != 0:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - GENERATOR_ERROR_BYTES))
                detail = errors.read().decode(errors="replace")
                raise RuntimeError(f"Pinned reasoning-gym generator failed: {detail}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def generated_row_count(
    wheel_path: StoragePath, excluded_generators: tuple[tuple[str, str], ...], python_hash_seed: int
) -> int:
    """The number of rows a whole run of the generator yields, from its pinned task registry."""
    with _generator_environment(wheel_path, python_hash_seed) as environment:
        (line,) = _generator_lines(["size", json.dumps(dict(excluded_generators))], environment)
    return int(line)


def generated_rows(
    wheel_path: StoragePath,
    generator_version: str,
    excluded_generators: tuple[tuple[str, str], ...],
    python_hash_seed: int,
    part: int,
    parts: int,
    indices: frozenset[int] | None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Run one part of ``generate.py`` with the unpacked generator wheel first on ``PYTHONPATH``.

    Yields the requested indices from this part. An irreproducible entry can
    differ from a full run; callers recovering original data must check its hash.
    """
    arguments = ["rows", generator_version, json.dumps(dict(excluded_generators)), str(part), str(parts)]
    if indices is not None:
        arguments += ["--indices", json.dumps(sorted(indices))]
    with _generator_environment(wheel_path, python_hash_seed) as environment:
        for line in _generator_lines(arguments, environment):
            record = json.loads(line)
            yield record["index"], record["row"]


@dataclass(frozen=True)
class GeneratedRows:
    """Read the generator wheel by running the pinned generator in ``count`` parts."""

    generator_version: str
    excluded_generators: tuple[tuple[str, str], ...]
    python_hash_seed: int
    count: int

    def size(self, wheel_path: StoragePath, _context: ConversionContext) -> int:
        return generated_row_count(wheel_path, self.excluded_generators, self.python_hash_seed)

    def __call__(
        self, wheel_path: StoragePath, _context: ConversionContext, part: int, indices: frozenset[int] | None
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        return generated_rows(
            wheel_path,
            self.generator_version,
            self.excluded_generators,
            self.python_hash_seed,
            part,
            self.count,
            indices,
        )


class RecordedScoringError(BaseModel):
    type: str
    message: str


class RecordedReward(BaseModel):
    candidate: str | None
    reward: float | None
    scoring_error: RecordedScoringError | None = None


class RecordedControls(BaseModel):
    """The scorer's rewards for the known answer and a fixed wrong answer, recorded at generation."""

    generator_version: str
    positive: RecordedReward
    negative: RecordedReward
    execution: str


def _task_solving_reference_defect(task_name: str, reference: str | None) -> ImportRejection | None:
    """Reject a reference that the repaired scorer would score 0 because it names ``Integral`` or ``Poly``.

    Python comments are ignored, as the scorer ignores them.
    """
    if task_name not in TASK_SOLVING_CLASSES or reference is None:
        return None
    found = TASK_SOLVING_CLASSES[task_name].search(PYTHON_COMMENT.sub("", reference))
    if found is None:
        return None
    return source_defect(
        "task_solving_reference",
        f"The {task_name} reference {reference!r} names {found.group()}, which the repaired scorer scores 0",
    )


def _wrong_reference_defect(task_name: str, metadata: Mapping[str, Any]) -> ImportRejection | None:
    """Reject an entry whose reference reasoning-gym computes wrongly in every release up to 0.1.25.

    ``family_relationships`` asks what person1 is to person2, but its in-law branch records person2's
    relation to person1 (fixed by https://github.com/open-thought/reasoning-gym/pull/542). An ``aiw``
    colleagues answer counts the female colleagues of only the first circle (fixed by
    https://github.com/open-thought/reasoning-gym/pull/576); the metadata does not record the counts, so
    every colleagues entry is rejected. To make a ``knight_swap`` puzzle impossible, the generator removes a
    knight move between a white and a black knight from the board it solves and scores on, but the question
    shows only the squares, so a "No" entry is rejected when the knights can swap on those squares.
    """
    relationship = metadata.get("relationship")
    if task_name == "family_relationships" and relationship in INVERTED_IN_LAW_RELATIONSHIPS:
        return source_defect(
            "wrong_reference",
            f"The family_relationships reference {relationship!r} is person2's relation to person1, "
            "but the question asks person1's relation to person2",
        )
    if task_name == "aiw" and metadata.get("task_type") == "colleagues":
        return source_defect(
            "wrong_reference", "The aiw colleagues reference counts the female colleagues of only the first circle"
        )
    if task_name == "knight_swap" and not metadata["is_possible"]:
        pieces = metadata["pieces"]
        shown_board = {
            square: [other for other in pieces if KnightSwapLogic.is_knight_move(square, other)] for square in pieces
        }
        swap = KnightSwapLogic.solve_swap(shown_board, pieces, metadata["start_turn"])
        if swap is not None:
            return source_defect(
                "wrong_reference",
                f"The knight_swap reference is No, but on the squares the question shows the knights swap in "
                f"{len(swap)} moves",
            )
    return None


def entry_reference_defect(task_name: str, reference: str | None, metadata: Mapping[str, Any]) -> ImportRejection | None:
    """Reject an entry whose reference, by its own fields, is wrong or is the input the question shows.

    ``sentence_reordering`` orders the shuffled words by each word's first position in the sentence, so a repeated
    word ends up next to its first occurrence. ``power_function`` prints a negative base without parentheses, so for
    an even exponent the expression in the question, ``-(b^e)`` by standard precedence, has the opposite sign of the
    reference ``(-b)^e``. A ``string_insertion`` input that contains none of the five patterns, and a
    ``string_manipulation`` input to which none of the selected rules applies, is its own reference, so copying the
    input earns full reward. ``pool_matrix`` pools with a stride equal to the kernel, so a kernel of size 1 returns
    the matrix the question shows. Nemotron Ultra rows carry the same fields, and its converter applies these checks
    too.
    """
    if reference is None:
        return None
    if task_name == "sentence_reordering":
        words = reference.split()
        if len(set(words)) < len(words):
            return source_defect(
                "wrong_reference",
                "The sentence_reordering reference moves each repeated word next to its first occurrence",
            )
    if task_name == "power_function" and metadata["base"] < 0 and metadata["exponent"] % 2 == 0:
        return source_defect(
            "wrong_reference",
            f"The question shows {metadata['base']}^{metadata['exponent']} without parentheses, which by standard "
            "precedence has the opposite sign of the reference",
        )
    if task_name in ("string_insertion", "string_manipulation") and reference == metadata["string"]:
        return source_defect("gold_leak", f"The {task_name} reference is the input the question shows")
    if task_name == "pool_matrix" and metadata["pool_size"] == 1:
        return source_defect("gold_leak", "A pool_matrix kernel of size 1 returns the input the question shows")
    return None


def convert_generated(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        entry = row.data["entry"]
        generation = row.data["generation"]
        reproducible = row.data["reproducible"]
        task_name = entry["metadata"]["source_dataset"]
        if task_name != generation["task"] or (entry["answer"] is not None and not isinstance(entry["answer"], str)):
            raise ValueError("Generated entry and generation provenance must identify the same task")
        recorded = RecordedControls.model_validate(row.data["recorded_pinned_generator_controls"])
    except (ValidationError, ValueError, KeyError, TypeError) as error:
        return ImportRejection(
            kind=ImportFailureKind.CONVERTER_ERROR, reason="invalid_generated_reasoning_entry", detail=str(error)
        )
    if reproducible is not True:
        return source_defect("irreproducible_entry", f"A fresh {task_name} dataset generates a different entry")
    if recorded.negative.reward == 1.0:
        return source_defect(
            "wrong_answer_scores_full",
            f"The {task_name} scorer gave the wrong answer {recorded.negative.candidate!r} the full reward",
        )
    if isinstance(entry["answer"], str) and not entry["answer"].strip():
        # The grader scores a blank reply 0, so a blank reference has no reply that earns full reward.
        return source_defect("invalid_entry", f"The {task_name} reference is blank")
    if rejection := _task_solving_reference_defect(task_name, entry["answer"]):
        return rejection
    if rejection := _wrong_reference_defect(task_name, entry["metadata"]):
        return rejection
    if rejection := entry_reference_defect(task_name, entry["answer"], entry["metadata"]):
        return rejection
    contract = {
        "task": task_name,
        "entry": entry,
        "generation": generation,
        "generator_version": GENERATOR_VERSION,
        "answer_extraction": "Whole reply, a single explicit answer, or an unambiguous A::B final line",
        "reward": "float(verifyit scorer repair or pinned reasoning_gym scorer)",
        "recorded_pinned_generator_controls": recorded.model_dump(mode="json"),
    }
    package = script_package(
        GENERATED_GRADE,
        {"contract": contract},
        environment=required_grader_environment(context),
        timeout=SCORER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
        env={"PYTHONHASHSEED": str(generation["python_hash_seed"])},
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=entry["question"]),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=reasoning_gym_answer_format(task_name),
        grader=package.grader,
        resources=ResourceGroups(verifier=package.resources),
    )


def generated_golden(task: TaskSpec) -> Reply | None:
    """The generator's recorded known answer, when the task has one."""
    candidate = grader_config(task)["contract"]["recorded_pinned_generator_controls"]["positive"]["candidate"]
    return answer_reply(task, candidate) if candidate is not None else None


def reply_instruction(instruction: str) -> str:
    """Ask for the answer in the reply where the instruction asked for ``/app/answer.txt``."""
    public = replace_phrases(instruction, ANSWER_FILE_DELIVERY)
    if public == instruction and DEFAULT_OUTPUT in instruction:
        # Unrecognized wording: keep it, and say where the reply ends up.
        public += ANSWER_FILE_NOTE
    return public


def convert_tasktrove(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    """A reply task graded by the pinned scorer with targeted repairs."""
    instruction, data = row.data.get("instruction"), row.data.get("verifier_data")
    if not isinstance(instruction, str) or not instruction.strip() or not isinstance(data, dict):
        return source_defect("missing_input", "Instruction and entry data are required")
    metadata = data.get("metadata")
    dataset = metadata.get("source_dataset") if isinstance(metadata, dict) else None
    if not isinstance(dataset, str) or not dataset:
        return unsupported("missing_scorer", "metadata.source_dataset is required")
    if not (isinstance(data.get("answer"), str) and data["answer"].strip()) and not (
        dataset == "propositional_logic" and data.get("answer") is None
    ):
        return source_defect("invalid_entry", "Entry answer must be a string")
    reference = data.get("answer")
    if reference is not None:
        # The grader scores only the Markdown answer section of a reply that has one.
        reference = extract_markdown_answer(reference) or reference
    if rejection := _task_solving_reference_defect(dataset, reference):
        return rejection
    if rejection := _wrong_reference_defect(dataset, metadata):
        return rejection
    if rejection := entry_reference_defect(dataset, reference, metadata):
        return rejection
    package = verifyit_package(
        ReasoningGymSpec(dataset=dataset),
        (inline_resource("entry.json", json.dumps(data).encode()),),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=reply_instruction(instruction)),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=reasoning_gym_answer_format(dataset),
        grader=package.grader,
        resources=ResourceGroups(verifier=package.resources),
        tags=("reasoning", "reasoning-gym", dataset.replace("_", "-"), "nemotron"),
    )
    return rewritten_task(task, original=instruction, reason=REWRITE_REASON)


def tasktrove_golden(task: TaskSpec) -> Reply | None:
    entry = json.loads(resource_bytes(next(item for item in task.resources.verifier if item.path == "entry.json")))
    candidate = entry["answer"]
    if candidate is None:
        candidate = entry["metadata"].get("example_answer")
    return answer_reply(task, candidate) if candidate is not None else None


GENERATED_CONTROLS = Controls(golden=generated_golden)
TASKTROVE_CONTROLS = Controls(golden=tasktrove_golden)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="reasoning_gym",
                upstream_name="open-thought/reasoning-gym",
                subset=None,
                build_path="MarinSkyRL",
                origin=SourceOrigin.REASONING_GYM,
                family="reasoning-gym",
                tags=("rlvr", "single-turn", "generator", "gym/reasoning_gym"),
            ),
            config=CurationRecipe(
                name="reasoning_gym_generated",
                source=UrlSource(
                    GENERATOR_URL,
                    GENERATOR_SHA256,
                    GENERATOR_ARCHIVE,
                    SourceFormat.GENERATED,
                    parts=GeneratedRows(GENERATOR_VERSION, EXCLUDED_GENERATORS, PYTHON_HASH_SEED, GENERATOR_PARTS),
                ),
                convert=convert_generated,
                version="7",
                intended_use=IntendedUse.TRAIN,
                rubric=GENERATED_RUBRIC,
                controls=GENERATED_CONTROLS,
                grader=GRADER_PACKAGES,
            ),
        ),
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-reasoning-gym-v2",
                upstream_name="laion/nemotron-gym-reasoning-gym-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="reasoning-gym",
                tags=("agentic", "multi-turn"),
                notes="Preserve upstream fractional scoring with targeted repairs to pinned scorers.",
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name="tasktrove-reasoning-gym",
                source=tasktrove_source(TASKTROVE_CONFIG),
                convert=TaskTroveConverter(TASKTROVE_CONFIG, convert_tasktrove),
                version="8",
                intended_use=IntendedUse.TRAIN,
                rubric=TASKTROVE_RUBRIC,
                controls=TASKTROVE_CONTROLS,
                grader=GRADER_PACKAGES,
            ),
        ),
    ]
