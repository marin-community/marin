# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert LeetCodeDataset's train problems with the source's own test harness as the grader."""

import hashlib
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.local.python_environment import build_python_environment
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage
from taskcompendium.models import GraderMachine, ScriptGrader, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizationChange, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.leetcode_harness import HarnessConfig
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.images.build import PYTHON_VERSION
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "newfacade/LeetCodeDataset"
REVISION = "215604aeed660029df7de2fea5a4d7b6ed476a08"
SOURCE_ID = "Newfacade:LeetCodeDataset"
VERSION = "leetcode-harness-grader-v4"
GRADER_REQUIREMENTS = ("sortedcontainers==2.4.0",)
"""The source's own eval environment provides sortedcontainers; the grader pins it hash-locked."""
GRADER_TIMEOUT = 330.0
MAX_QUALIFICATION_EVIDENCE_CHARS = 400
HARNESS_DEFECT = "harness_defect"
INCOMPLETE_CONTRACT = "incomplete_leetcode_contract"
COMPLETION_INSTRUCTION = "\nReturn the complete Python solution in this format:\n```python\n# solution\n```"
LEETCODE_GRADE = grade_script(HERE / "leetcode_grade.py", *shipped_files(HERE, "leetcode_harness.py"))


def reference_qualification(task_id: str, answer: str, package: GraderPackage) -> ImportRejection | None:
    """Return None for a passing reference, or a rejection carrying its failure evidence.

    Environment provisioning failures propagate so they cannot exclude valid source rows.
    """
    grader = package.grader
    assert isinstance(grader, ScriptGrader) and isinstance(grader.placement, GraderMachine)
    lock = grader.placement.environment.packages_lock
    if lock is None:
        raise ValueError("LeetCode reference qualification requires the grader's package lock")
    with tempfile.TemporaryDirectory(prefix="leetcode-reference-qualification-") as temporary:
        root = Path(temporary)
        for resource in package.resources:
            path = root / resource.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resource_bytes(resource))
        answer_path = root / "answer.txt"
        answer_path.write_text(answer)
        lock_path = root / "requirements.lock"
        lock_path.write_text(StoragePath(lock).read_text())
        environment_root = (
            Path.home()
            / ".cache"
            / "marin"
            / "leetcode-reference"
            / f"{PYTHON_VERSION}-{hashlib.sha256(lock_path.read_bytes()).hexdigest()}"
        )
        environment = build_python_environment(environment_root, lock_path, PYTHON_VERSION, only_binary=True)
        try:
            completed = subprocess.run(
                [
                    str(environment.python),
                    "-E",
                    str(root / Path(grader.argv[1]).name),
                    *grader.argv[2:],
                    str(root / "config.json"),
                    str(answer_path),
                ],
                cwd=root,
                env={**os.environ, **grader.env},
                capture_output=True,
                text=True,
                timeout=grader.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return source_defect(HARNESS_DEFECT, f"{task_id}: packaged grader timed out after {grader.timeout:.0f}s")
    reward = completed.stdout.strip()
    if completed.returncode == 0 and reward == "1":
        return None
    evidence = completed.stderr.strip()[-MAX_QUALIFICATION_EVIDENCE_CHARS:]
    if completed.returncode == 0 and reward == "0":
        return source_defect(
            "harness_rejects_reference_solution",
            f"{task_id}: source reference failed the shipped check() harness: {evidence or 'reward 0'}",
        )
    detail = evidence or f"grader exit {completed.returncode}, stdout {reward[-MAX_QUALIFICATION_EVIDENCE_CHARS:]!r}"
    return source_defect(HARNESS_DEFECT, f"{task_id}: packaged grader cannot execute the source reference: {detail}")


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
        asdict(config),
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    rejection = reference_qualification(native["task_id"], native["completion"], package)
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
            notes=(
                "The source query supplies the problem statement and starter code. The candidate's complete "
                "solution runs with the source preamble and check(candidate) in a bounded child process; "
                "only the parent emits a reward. Conversion qualifies the source reference with that same "
                "packaged grader in its locked Python environment and retains rejection diagnostics. "
                "The reference remains private provenance. Only the train split is registered."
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
