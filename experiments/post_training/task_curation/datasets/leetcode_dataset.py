# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert LeetCodeDataset's train problems with the source's own test harness as the grader."""

import subprocess
import sys
import tempfile
from pathlib import Path

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import GRADE_ARGV, grade_script, script_package, shipped_files
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import TaskResource, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizationChange, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "newfacade/LeetCodeDataset"
REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"
SOURCE_ID = "Newfacade:LeetCodeDataset"
VERSION = "leetcode-harness-grader-v2"
"""The converter identity of the retained release's measurement.

#12588 shipped the v3 grader in a child process but bumped this version without
the reconversion its own message requires, so the retained 2,639-task release
kept its v2-measured qualification and every ``all_sources()`` path refused the
intake. The pin stays v2 until the v3 reconversion lands with fresh
qualification; the harness code below is version-agnostic.
"""
TRAIN_COUNT = 2641
GRADER_REQUIREMENTS = ("sortedcontainers==2.4.0",)
"""The source's own eval environment provides sortedcontainers; the grader pins it hash-locked."""
GRADER_TIMEOUT = 330.0
MAX_QUALIFICATION_EVIDENCE_CHARS = 400
COMPLETION_INSTRUCTION = "\nReturn the complete Python solution in this format:\n```python\n# solution\n```"
LCB_GRADE = grade_script(HERE / "leetcode_grade.py", *shipped_files(HERE, "leetcode_harness.py"))

REFERENCE_QUALIFICATION_EVIDENCE: dict[str, str] = {}
"""Per-task evidence for the typed reference-qualification exclusions, sealed by the census runner."""


def reference_qualification(task_id: str, answer: str, resources: tuple[TaskResource, ...]) -> ImportRejection | None:
    """Run the packaged grader on the source reference and record evidence for any rejection."""
    with tempfile.TemporaryDirectory(prefix="leetcode-reference-qualification-") as temporary:
        root = Path(temporary)
        for resource in resources:
            path = root / resource.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resource_bytes(resource))
        answer_path = root / "answer.txt"
        answer_path.write_text(answer)
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    str(root / Path(GRADE_ARGV[1]).name),
                    str(root / "config.json"),
                    str(answer_path),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=GRADER_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            REFERENCE_QUALIFICATION_EVIDENCE[task_id] = (
                f"the packaged grader timed out after {GRADER_TIMEOUT:.0f}s on the source reference"
            )
            return source_defect(
                "harness_defect",
                "The shipped harness times out on the source's own reference solution; see the sealed "
                "reference-qualification evidence",
            )
    reward = completed.stdout.strip()
    if completed.returncode == 0 and reward == "1":
        return None
    evidence = completed.stderr.strip()[-MAX_QUALIFICATION_EVIDENCE_CHARS:]
    if completed.returncode == 0 and reward == "0":
        REFERENCE_QUALIFICATION_EVIDENCE[task_id] = evidence or "reward 0"
        return source_defect(
            "harness_rejects_reference_solution",
            "The source's own reference solution fails the shipped check() harness; see the sealed "
            "reference-qualification evidence",
        )
    REFERENCE_QUALIFICATION_EVIDENCE[task_id] = evidence or (
        f"grader exit {completed.returncode}, stdout {reward[-MAX_QUALIFICATION_EVIDENCE_CHARS:]!r}"
    )
    return source_defect(
        "harness_defect",
        "The shipped harness cannot execute the source's own reference solution; see the sealed "
        "reference-qualification evidence",
    )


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
        return source_defect("incomplete_leetcode_contract", "The task fields with a nonempty query are required")
    for field in ("prompt", "starter_code", "entry_point", "test", "completion"):
        if not isinstance(native[field], str) or not native[field].strip():
            return source_defect("incomplete_leetcode_contract", f"{field} must be nonempty text")
    callable_name = native["entry_point"].replace("(", " ").split()[-1].split(".")[-1]
    if callable_name not in native["starter_code"]:
        return source_defect("entry_point_not_in_starter", "The entry point must name the starter code's callable")
    if "def check(" not in native["test"]:
        return source_defect("missing_check_harness", "The source test harness must define check(candidate)")
    config = {
        "preamble": native["prompt"],
        "starter_code": native["starter_code"],
        "entry_point": native["entry_point"],
        "test_source": native["test"],
        "task_id": native["task_id"],
    }
    package = script_package(
        LCB_GRADE,
        config,
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    rejection = reference_qualification(native["task_id"], native["completion"], package.resources)
    if rejection is not None:
        return rejection
    events = (TextMessage(role="user", content=native["query"] + COMPLETION_INSTRUCTION),)
    task = conversation_task(row, events=events, package=package).model_copy(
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


def source(files: tuple[str, ...]) -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.NEWFACADE,
            upstream_dataset="LeetCodeDataset",
            upstream_name="LeetCodeDataset",
            build_path=VERSION,
            family="code",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKSPEC,
            count=TRAIN_COUNT,
            notes=(
                "The source's own check(candidate) test harness is the grader: the context is the verbatim native "
                "query — the source's own complete framing, measured to carry the problem statement and starter "
                "code verbatim in every row (the v1 binding of the boilerplate prompt field was rejected by "
                "SAMPLE and is superseded) — the candidate completes it in a fenced block, and the "
                "shipped runner execs the source's own runtime preamble (the prompt's imports and helper "
                "classes, compiled in every native row; the truncated starter_code stays provenance and is "
                "never executed), the candidate's block, and the shipped harness verbatim. Every task passes a "
                "conversion-time CPU qualification: the source's own reference solution must pass the shipped "
                "harness; failures are typed per-task source-defect exclusions with sealed evidence, never "
                "grader edits. The grader environment pins sortedcontainers==2.4.0 (the source's own eval "
                "environment provides it) compiled to a hash lock. Passing replies score 1, and candidate failures "
                "and timeouts score 0. Harness defects exit nonzero as infrastructure errors. The reference stays "
                "private provenance, never judge gold. The train split (2,641 rows) is the population; the test "
                "split (228 rows) stays held out as shipped. The completion format instruction is recorded as a "
                "normalization. No live execution is claimed by conversion."
            ),
        ),
        config=CurationRecipe(
            name="leetcode-harness-grader",
            version=VERSION,
            source=HfSource(REPO, REVISION, files, SourceFormat.JSONL),
            grader=Environment(requirements=GRADER_REQUIREMENTS),
            convert=convert_problem,
            intended_use=IntendedUse.TRAIN,
        ),
        pipeline=process_rows,
    )
