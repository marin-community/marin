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
Taskforge authored, and an empty submission alone never shows that the grader gives credit.
A Verifyit judge must declare a supported rubric and name the hosted counterpart in the release.
A fresh grader-machine placement is supported for conversation answers with inline verifier
resources and no collection from the task machine.
"""

import json
from dataclasses import replace
from types import MappingProxyType

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AnswerType,
    Grader,
    GraderMachine,
    TaskSpec,
    VerifyitGrader,
    grader_collects_task_machine,
    judge_spec,
)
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
from verifyit.grade import InvalidTask
from verifyit.judge_contract import validated_judge_spec
from verifyit.spec import RUBRIC_CHECKLIST, RUBRIC_LABELS, RUBRIC_REFERENCE, JudgeSpec

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.environment_fidelity import missing_environment
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

CONVERTER_VERSION = "5"
BUILD_PATH = "Taskforge"
FAMILY = "synthetic-cross-domain"
SUPPORTED_JUDGE_RUBRICS = frozenset({RUBRIC_CHECKLIST, RUBRIC_LABELS, RUBRIC_REFERENCE})
HOSTED_COUNTERPARTS = MappingProxyType(
    {
        "teacher-deepseek-v4.1-flash-1214": "mistralai/mistral-5-flash",
        "teacher-mistral-5-flash-preview": "deepseek/deepseek-v4.1-flash-1214",
    }
)
TAGS = ("rlvr", "synthetic", "taskforge")
IDENTITY_REASON = "release row identity replaces the Taskforge task identity"
NO_ENVIRONMENT = "no_declared_environment"
UNBUILDABLE_GOLDEN = "unbuildable_golden_control"
MACHINE_SHAPE = "machine_shape_not_carried"
MISSING_GOLDEN = "missing_golden_control"
JUDGE_GRADED = "judge_graded"

ORACLE_SOLVE_SCRIPT = "solution/solve.sh"
ORACLE_ANSWER_FILE = "solution/answer.txt"
STAGED_ORACLE_ANSWER = "/solution/answer.txt"
ORACLE_SOLVE_COMMAND = "bash /solution/solve.sh"


def _supports_hosted_judge_placement(grader: VerifyitGrader, answer_type: AnswerType) -> bool:
    # The remote judge reads the captured reply and inline context without launching a verifier machine.
    return grader.placement is None or (
        isinstance(grader.placement, GraderMachine)
        and answer_type in CONVERSATION_ANSWERS
        and not grader_collects_task_machine(grader)
    )


def _validate_hosted_judge(grader: Grader, answer_type: AnswerType, judge: JudgeSpec) -> None:
    """Validate that a Verifyit judge grader uses a supported placement, rubric, and hosted counterpart."""
    if (
        not isinstance(grader, VerifyitGrader)
        or not _supports_hosted_judge_placement(grader, answer_type)
        or judge.rubric not in SUPPORTED_JUDGE_RUBRICS
        or judge.model not in HOSTED_COUNTERPARTS.values()
    ):
        raise InvalidTask("expected a supported judge placement and rubric bound to a hosted counterpart")
    validated_judge_spec(judge)


def bind_hosted_judge(task: TaskSpec, author: str, counterpart: str) -> tuple[TaskSpec, str | None]:
    """Bind a Taskforge release row's judge model to its hosted counterpart, keeping its placement.

    Called by the #188 Taskforge release exporter so exported rows match ``_bound_task``.

    Returns:
        ``(updated_task, hosted_model)`` when ``task`` uses a judge grader, or ``(task, None)``
        when ``task`` is not judge-graded.
    """
    grader = task.grader
    judge = judge_spec(grader)
    if judge is None:
        return task, None
    hosted = HOSTED_COUNTERPARTS.get(author)
    if hosted is None or judge.model not in ("", counterpart):
        raise ValueError(f"Cannot bind the hosted counterpart for {task.id}")
    bound = replace(judge, model=hosted)
    try:
        _validate_hosted_judge(grader, task.answer_type, bound)
    except InvalidTask as error:
        raise ValueError(f"{task.id}: {error}") from error
    assert isinstance(grader, VerifyitGrader)
    package = verifyit_package(bound, placement=grader.placement)
    return task.model_copy(update={"grader": package.grader}), hosted


def _unbuildable_golden(task: TaskSpec) -> str | None:
    """Why the task's solution files cannot produce a submission its grader reads, or ``None``."""
    oracle = {resource.path for resource in task.resources.oracle}
    replies = task.answer_type in CONVERSATION_ANSWERS
    if replies and ORACLE_SOLVE_SCRIPT in oracle and ORACLE_ANSWER_FILE not in oracle:
        return "the solve script of a reply-graded task records no answer to submit"
    if not replies and ORACLE_ANSWER_FILE in oracle and ORACLE_SOLVE_SCRIPT not in oracle:
        return "the recorded answer of a file- or state-graded task has no solve script to write it"
    return None


def _bound_task(task: TaskSpec, row: RawRow) -> NormalizedTask | ImportRejection:
    reason = missing_environment(task)
    if reason is not None:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=NO_ENVIRONMENT, detail=f"{task.id}: {reason}")
    if (judge := judge_spec(task.grader)) is not None:
        try:
            _validate_hosted_judge(task.grader, task.answer_type, judge)
        except InvalidTask as error:
            return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=JUDGE_GRADED, detail=f"{task.id}: {error}")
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
