# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert LeetCodeDataset's train problems with the source's own test harness as the grader."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import StatedFormat, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    RawRow,
    Reply,
    TaskSpec,
)
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.leetcode_harness import HarnessConfig
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
REPO = "newfacade/LeetCodeDataset"
REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"
TRAIN_FILES = ("LeetCodeDataset-train.jsonl",)
UPSTREAM_DATASET = "LeetCodeDataset"
SOURCE_ID = source_identifier(SourceOrigin.NEWFACADE, UPSTREAM_DATASET, None, None)
VERSION = "leetcode-harness-grader-v7"
GRADER_REQUIREMENTS = ("sortedcontainers==2.4.0",)
"""The source's own eval environment provides sortedcontainers; the grader pins it hash-locked."""
GRADER_TIMEOUT = 330.0
INCOMPLETE_CONTRACT = "incomplete_leetcode_contract"
COMPLETION_INSTRUCTION = "\nReturn the complete Python solution in this format:\n```python\n# solution\n```"
LIVE_CODE_BENCH_HELD_OUT_START = "2023-05-01"
"""Problems published on or after this date fall inside LiveCodeBench release_v6's LeetCode window."""
LEETCODE_GRADE = grade_script(HERE / "leetcode_grade.py", *shipped_files(HERE, "leetcode_harness.py"))


def select_train_row(row: dict[str, Any], _context: ConversionContext) -> bool:
    """Keep only problems dated before the LiveCodeBench window, dropping undated rows."""
    date = row.get("estimated_date")
    return isinstance(date, str) and len(date) == 10 and date < LIVE_CODE_BENCH_HELD_OUT_START


def reference_solution(task: TaskSpec) -> Reply | None:
    """The source's own reference completion, kept in the private grader config."""
    completion = grader_config(task).get("reference_solution")
    return answer_reply(task, completion) if isinstance(completion, str) else None


CONTROLS = Controls(golden=reference_solution, memory_mb=CODE_GRADER_MEMORY_MB)


def convert_problem(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    native = dict(row.data)
    required = {
        "prompt",
        "starter_code",
        "entry_point",
        "test",
        "task_id",
        "difficulty",
        "query",
        "response",
        "completion",
    }
    if not required <= set(native) or not isinstance(native["query"], str) or not native["query"].strip():
        return source_defect(INCOMPLETE_CONTRACT, "The task fields with a nonempty query are required")
    for field in ("prompt", "starter_code", "entry_point", "test", "completion"):
        if not isinstance(native[field], str) or not native[field].strip():
            return source_defect(INCOMPLETE_CONTRACT, f"{field} must be nonempty text")
    callable_name = native["entry_point"].replace("(", " ").split()[-1].split(".")[-1]
    if callable_name not in native["starter_code"]:
        return source_defect("entry_point_not_in_starter", "The entry point must name the starter code's callable")
    if "def check(" not in native["test"]:
        return source_defect("missing_check_harness", "The source test harness must define check(candidate)")
    config = HarnessConfig(
        preamble=native["prompt"],
        starter_code=native["starter_code"],
        entry_point=native["entry_point"],
        test_source=native["test"],
        task_id=native["task_id"],
    )
    package = script_package(
        LEETCODE_GRADE,
        {**asdict(config), "reference_solution": native["completion"]},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    events = (TextMessage(role="user", content=native["query"] + COMPLETION_INSTRUCTION),)
    task = conversation_task(row, events=events, package=package, answer_format=StatedFormat()).model_copy(
        update={
            "tags": ("train", "code", "test-runner", "leetcode"),
            "labels": {"source_id": SOURCE_ID, "native_task_id": native["task_id"], "difficulty": native["difficulty"]},
        }
    )
    change = NormalizationChange(
        field="context.events",
        reason=(
            "Append the completion format instruction to the source's complete query framing; the harness and "
            "starter code stay verbatim."
        ),
        original=(
            "The native query is the source's own complete framing (expert-programmer wrapper, problem "
            "statement, format instruction and starter code) but does not fix a reply envelope."
        ),
        replacement=(
            "The task adds the fenced-block completion instruction so the grader can extract the candidate's code."
        ),
    )
    return NormalizedTask(task, (change,))


def source() -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.NEWFACADE,
            upstream_dataset=UPSTREAM_DATASET,
            upstream_name=UPSTREAM_DATASET,
            build_path=VERSION,
            family="code",
            data_restriction=DataRestriction.OPEN,
            notes=(
                f"The source's own check(candidate) test harness is the grader. The context is the verbatim native "
                "query — the source's own complete framing, measured to carry the problem statement and starter "
                "code verbatim in every row — and the candidate completes it in a fenced block. The shipped "
                "runner execs the source's own runtime preamble (the prompt's imports and helper classes, "
                "compiled in every native row; the truncated starter_code stays provenance and is never "
                "executed) and the candidate's block in a bounded child process, and the source's harness in "
                "the parent, so a verdict is never produced in the process that runs candidate code. Each "
                "candidate result crosses to the parent as plain data and is rebuilt with the grader's own "
                "types. The grader "
                f"environment pins {GRADER_REQUIREMENTS[0]} (the source's own eval environment provides it) "
                "compiled to a hash lock. Reward 1 when every harness assertion passes; candidate failures, "
                "exits and timeouts score 0, and harness defects exit nonzero as infrastructure errors. The "
                "grader config keeps the reference completion for the recipe's golden control and is removed "
                "from disk once read, before any candidate code runs, so a submission can read neither the "
                "reference nor the expected outputs. The train split is the population: problems dated "
                f"{LIVE_CODE_BENCH_HELD_OUT_START} or later are held out inside LiveCodeBench release_v6's LeetCode "
                "window, and the test split "
                "(228 rows) stays held out as shipped. The completion format instruction is recorded as a "
                "normalization. No live execution is claimed by conversion."
            ),
        ),
        config=CurationRecipe(
            name="leetcode-harness-grader",
            version=VERSION,
            source=HfSource(REPO, REVISION, TRAIN_FILES, SourceFormat.JSONL, select=select_train_row),
            grader=Environment(requirements=GRADER_REQUIREMENTS),
            convert=convert_problem,
            intended_use=IntendedUse.TRAIN,
            controls=CONTROLS,
        ),
        pipeline=process_rows,
    )
