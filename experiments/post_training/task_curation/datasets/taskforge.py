# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge releases: tasks that Taskforge authored, validated and accepted (marin#10152).

Each release row serializes one TaskSpec that Taskforge wrote. The converter keeps every
contract and binds the row's derived identity, recording the Taskforge task id and source it
replaces. It rejects a task that needs a machine but declares no environment (Taskforge ran these
in its ShellSim sandbox), since curation cannot provision one. A task's authored reference
solution, in its ``oracle`` resources, is its golden control; without one, its in-process grader's
reference answer is. The converter rejects a task whose solution files cannot produce a submission
its grader reads, and a task with no golden control: the releases do not carry the controls that
Taskforge authored, and an empty submission alone never shows that the grader gives credit. It
rejects a task graded by an LLM judge, which these releases are meant to leave out.

Many GLM tasks in the releases stage their inputs one level too deep: resource paths repeat the
working directory (``app/app/data.csv`` for working directory ``/app``), so the files land in
``/app/app`` while the prompt and grader use ``/app``. The converter strips the repeated directory.
It rejects a task whose prompt, grader or files name the doubled directory, or whose doubled and
single copies of a file differ, since either one leaves the intended location unclear.
"""

import json
import re
from collections.abc import Iterator

from finestore.rl.status_taxonomy import DataRestriction
from pydantic import ValidationError
from shellbox.image import TaskResource
from taskcompendium.models import CONVERSATION_ANSWERS, ResourceGroups, TaskSpec, VerifyitGrader, grades_with_judge
from taskcompendium.pipeline.controls import answer_reply, reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ControlSubmission,
    Converter,
    ImportFailureKind,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    OracleCommand,
    RawRow,
)
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.environment_fidelity import missing_environment
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

CONVERTER_VERSION = "5"
BUILD_PATH = "Taskforge"
FAMILY = "synthetic-cross-domain"
TAGS = ("rlvr", "synthetic", "taskforge")
IDENTITY_REASON = "release row identity replaces the Taskforge task identity"
NO_ENVIRONMENT = "no_declared_environment"
UNBUILDABLE_GOLDEN = "unbuildable_golden_control"
MACHINE_SHAPE = "machine_shape_not_carried"
MISSING_GOLDEN = "missing_golden_control"
JUDGE_GRADED = "judge_graded"
DOUBLED_WORKDIR = "doubled_working_directory"
WORKDIR_REASON = "inputs repeated the working directory and were staged one level below it"

ORACLE_SOLVE_SCRIPT = "solution/solve.sh"
ORACLE_ANSWER_FILE = "solution/answer.txt"
STAGED_ORACLE_ANSWER = "/solution/answer.txt"
ORACLE_SOLVE_COMMAND = "bash /solution/solve.sh"


def _unbuildable_golden(task: TaskSpec) -> str | None:
    """Why the task's solution files cannot produce a submission its grader reads, or ``None``."""
    oracle = {resource.path for resource in task.resources.oracle}
    replies = task.answer_type in CONVERSATION_ANSWERS
    if replies and ORACLE_SOLVE_SCRIPT in oracle and ORACLE_ANSWER_FILE not in oracle:
        return "the solve script of a reply-graded task records no answer to submit"
    if not replies and ORACLE_ANSWER_FILE in oracle and ORACLE_SOLVE_SCRIPT not in oracle:
        return "the recorded answer of a file- or state-graded task has no solve script to write it"
    return None


def _doubled_prefix(task: TaskSpec) -> str | None:
    """The resource path prefix that repeats the working directory, such as ``app/app/``."""
    workdir = (task.environment_requirements.working_directory or "").strip("/")
    return f"{workdir}/{workdir}/" if workdir else None


def _strings(value: object, key: str = "") -> Iterator[str]:
    """Every string in a JSON value, except setup commands.

    Taskforge setup commands that name the doubled directory only copy a file out of it when it
    exists; once the inputs sit in the working directory they do nothing.
    """
    if key == "setup_commands":
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, member in value.items():
            yield from _strings(member, name)
    elif isinstance(value, list):
        for member in value:
            yield from _strings(member)


def _names_doubled_directory(task: TaskSpec, prefix: str) -> bool:
    """Whether the prompt, grader or any file names the doubled directory as an absolute path."""
    pattern = re.compile(re.escape("/" + prefix.rstrip("/")) + r"(?![\w.-])")
    if any(pattern.search(text) for text in _strings(task.model_dump(mode="json", exclude={"resources"}))):
        return True
    groups = task.resources
    resources = groups.all + groups.worker + groups.oracle + groups.verifier
    return any(pattern.search(resource_bytes(resource).decode(errors="replace")) for resource in resources)


def _undoubled_inputs(groups: ResourceGroups, prefix: str) -> dict[str, tuple[TaskResource, ...]] | str:
    """The ``all`` and ``worker`` inputs with the repeated directory stripped once, or why that is unsafe.

    The worker receives both groups, so one path may appear only once across them. Of two copies with
    the same bytes, the ``all`` copy stays, because the oracle and verifier receive that group too.
    """
    staged: dict[str, TaskResource] = {}
    kept: dict[str, tuple[TaskResource, ...]] = {}
    for group, resources in (("all", groups.all), ("worker", groups.worker)):
        members: list[TaskResource] = []
        # Within a group, files already in the working directory come first and win over doubled copies.
        for resource in sorted(resources, key=lambda resource: resource.path.startswith(prefix)):
            path = resource.path[len(prefix) // 2 :] if resource.path.startswith(prefix) else resource.path
            existing = staged.get(path)
            if existing is None:
                staged[path] = resource.model_copy(update={"path": path})
                members.append(staged[path])
            elif resource_bytes(existing) != resource_bytes(resource):
                return f"the copies of {path} hold different bytes"
        kept[group] = tuple(members)
    return kept


def _fix_doubled_workdir(task: TaskSpec) -> tuple[TaskSpec, NormalizationChange | None] | ImportRejection:
    prefix = _doubled_prefix(task)
    groups = task.resources
    if prefix is None or not any(resource.path.startswith(prefix) for resource in groups.all + groups.worker):
        return task, None

    def rejection(detail: str) -> ImportRejection:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT, reason=DOUBLED_WORKDIR, detail=f"{task.id}: {detail}"
        )

    if _names_doubled_directory(task, prefix):
        return rejection(f"the task text names the doubled directory /{prefix.rstrip('/')}")
    inputs = _undoubled_inputs(groups, prefix)
    if isinstance(inputs, str):
        return rejection(inputs)
    moved = task.model_copy(update={"resources": groups.model_copy(update=inputs)})
    try:
        # model_copy skips validation, and a moved input can still collide with an oracle or verifier file.
        fixed = TaskSpec.model_validate_json(moved.model_dump_json())
    except ValidationError as error:
        reasons = "; ".join(problem["msg"] for problem in error.errors(include_input=False))
        return rejection(f"the task is invalid once its inputs move: {reasons}")
    paths = sorted(resource.path for resource in groups.all + groups.worker if resource.path.startswith(prefix))
    change = NormalizationChange(
        field="resources",
        reason=WORKDIR_REASON,
        original=json.dumps(paths),
        replacement=json.dumps([path[len(prefix) // 2 :] for path in paths]),
    )
    return fixed, change


def _bound_task(task: TaskSpec, row: RawRow) -> NormalizedTask | ImportRejection:
    staged = _fix_doubled_workdir(task)
    if isinstance(staged, ImportRejection):
        return staged
    task, staging_change = staged
    reason = missing_environment(task)
    if reason is not None:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=NO_ENVIRONMENT, detail=f"{task.id}: {reason}")
    if grades_with_judge(task.grader):
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED, reason=JUDGE_GRADED, detail=f"{task.id}: grading needs an LLM judge"
        )
    defect = _unbuildable_golden(task)
    if defect is not None:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT, reason=UNBUILDABLE_GOLDEN, detail=f"{task.id}: {defect}"
        )
    if reference_solution(task) is None:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason=MISSING_GOLDEN,
            detail=f"{task.id}: no solution files and no in-process reference answer",
        )
    bound = task.model_copy(update={"id": row.id, "source": row.source})
    changes = (
        NormalizationChange(field="id", reason=IDENTITY_REASON, original=task.id, replacement=bound.id),
        NormalizationChange(
            field="source",
            reason=IDENTITY_REASON,
            original=task.source.model_dump_json(),
            replacement=bound.source.model_dump_json(),
        ),
        *((staging_change,) if staging_change is not None else ()),
    )
    return NormalizedTask(bound, changes)


def canonical_task(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """A release row that serializes the task spec."""
    return _bound_task(TaskSpec.model_validate_json(row.data[TASK_SPEC_COLUMN]), row)


def lowered_task(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """A release row that serializes the lowered envelope: the task spec beside its machine shapes.

    The task keeps only its spec, so a kept task's envelope must declare default machine shapes.
    """
    spec = LoweredSpec.from_document(json.loads(row.data[LOWERED_TASK_SPEC_COLUMN]))
    bound = _bound_task(spec.task, row)
    if isinstance(bound, ImportRejection) or spec.task_machine == spec.verifier_machine == MachineShape():
        return bound
    return ImportRejection(
        kind=ImportFailureKind.UNSUPPORTED,
        reason=MACHINE_SHAPE,
        detail=f"{spec.task.id}: task machine {spec.task_machine}, verifier machine {spec.verifier_machine}",
    )


def reference_solution(task: TaskSpec) -> ControlSubmission | None:
    """The task's authored reference solution as its golden submission.

    The solve script writes a file- or state-graded task's submission. A reply-graded task submits
    its recorded answer, after its solve script runs when it has one; a verifyit grader receives the
    recorded answer directly. A task without solution files submits its in-process grader's
    reference answer, or has no golden submission.
    """
    oracle = {resource.path: resource for resource in task.resources.oracle}
    answer = oracle.get(ORACLE_ANSWER_FILE)
    if ORACLE_SOLVE_SCRIPT not in oracle:
        return reference_reply(task) if answer is None else answer_reply(task, resource_bytes(answer).decode())
    if task.answer_type not in CONVERSATION_ANSWERS:
        return OracleCommand(ORACLE_SOLVE_COMMAND)
    assert answer is not None, "conversion rejects a reply-graded solve script without a recorded answer"
    if isinstance(task.grader, VerifyitGrader):
        # Verifyit reads only the reply, and controls can grade it in process, with no machine for the script.
        return answer_reply(task, resource_bytes(answer).decode())
    return OracleCommand(ORACLE_SOLVE_COMMAND, answer_file=STAGED_ORACLE_ANSWER)


def _release(
    *, name: str, upstream_name: str, repository: str, revision: str, convert: Converter, notes: str
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset=name,
            upstream_name=upstream_name,
            build_path=BUILD_PATH,
            origin=SourceOrigin.MARIN,
            family=FAMILY,
            tags=TAGS,
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes=notes,
        ),
        config=CurationRecipe(
            name=name,
            version=CONVERTER_VERSION,
            source=HfSource(repository, revision, (TASKS_FILENAME,), SourceFormat.PARQUET),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            controls=Controls(golden=reference_solution),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _release(
            name="forge-main-20261117",
            upstream_name="Taskforge GLM main split, 2026-11-17",
            repository="open-athena/forge-main-taskcompendium-20261117",
            revision="2f1155cb0278fbb3dd4ee5b0685ae68800d2a143",
            convert=lowered_task,
            notes=(
                "4,000 GLM-5.3 tasks from Taskforge's 1,999-skill curriculum run, selected for skill coverage "
                "from its clean accepts. Taskforge's own controls and solver trials ran in its local sandbox, "
                "not in the declared images."
            ),
        ),
        _release(
            name="forge-main-remainder-20261207",
            upstream_name="Taskforge GLM main split remainder, 2026-12-07",
            repository="open-athena/forge-main-remainder-candidate-20261207",
            revision="b2d85dbc6994d7500ee3386189b687f72e4fdcc3",
            convert=canonical_task,
            notes=(
                "The confirmed accepts of the same GLM-5.3 curriculum run outside forge-main-20261117: later "
                "confirmations, rebuilds and reruns. Tasks graded by the decision model are left out."
            ),
        ),
        _release(
            name="taskforge-kimi-rich-20261207",
            upstream_name="Taskforge Kimi rich snapshot, 2026-12-07",
            repository="open-athena/taskforge-kimi-rich-candidate-20261207",
            revision="9cb77048bbada95b72441191648956315815f940",
            convert=canonical_task,
            notes=(
                "Accepted tasks from Taskforge's run on web-grounded Kimi proposals, as of the 2026-12-07 "
                "snapshot. Tasks graded by the decision model are left out."
            ),
        ),
    ]
