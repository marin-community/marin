# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge releases: tasks that Taskforge authored, validated and accepted (marin#10152).

Each release row serializes one TaskSpec that Taskforge wrote. The converter keeps every
contract and binds the row's derived identity, recording the Taskforge task id and source it
replaces. It rejects a task that needs a machine but declares no environment (Taskforge ran these
in its ShellSim sandbox), since curation cannot provision one. A task's authored reference
solution, in its ``oracle`` resources, is its golden control; without one, its in-process grader's
reference answer is. The converter rejects a task whose solution files cannot produce a submission
its grader reads, and a task with no golden control. A private versioned controls field supplies
an authored positive and negative instead of the legacy solution lookup. It rejects a task
that needs an LLM judge, which these releases are meant to leave out.
"""

import json
from collections.abc import Mapping
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    AnswerType,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grades_with_judge,
)
from taskcompendium.pipeline.controls import answer_reply, reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    AuthoredControlPair,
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
    Reply,
)
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.calibforge_publish import TASKS_FILENAME
from experiments.post_training.task_curation.environment_fidelity import missing_environment
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec, MachineShape
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.taskforge_release_controls import (
    CONTROLS_COLUMN,
    decode_release_controls,
    released_task_payload,
)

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
INVALID_AUTHORED_CONTROLS = "invalid_authored_controls"
UNSUPPORTED_AUTHORED_CONTROLS = "unsupported_authored_controls"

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


class UnsupportedAuthoredControls(ValueError):
    """The current replay cannot preserve an authored submission."""


def authored_pair(task: TaskSpec, data: Mapping[str, Any]) -> AuthoredControlPair | None:
    """Decode a private pair without adding its contents to the TaskSpec."""
    if CONTROLS_COLUMN not in data:
        return None
    task_payload, runtime_payload = released_task_payload(data)
    payload = data[CONTROLS_COLUMN]
    if not isinstance(payload, str):
        raise ValueError("authored controls must be a serialized document")
    pair = decode_release_controls(payload, task_payload=task_payload, runtime_payload=runtime_payload)
    if (
        task.answer_type not in CONVERSATION_ANSWERS
        or task.answer_type == AnswerType.NATIVE_ACTION
        or pair.golden.files
        or pair.negative.files
    ):
        # Do not drop workspace files or reinterpret them as replies.
        raise UnsupportedAuthoredControls("authored replay currently supports reply-only controls")
    return AuthoredControlPair(
        golden=Reply(TextMessage(role="assistant", content=pair.golden.reply)),
        negative=Reply(TextMessage(role="assistant", content=pair.negative.reply)),
        negative_requires_rejection=pair.negative_outcome == "rejected",
    )


def _control_rejection(task: TaskSpec, data: Mapping[str, Any]) -> ImportRejection | None:
    try:
        pair = authored_pair(task, data)
    except UnsupportedAuthoredControls as error:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED, reason=UNSUPPORTED_AUTHORED_CONTROLS, detail=str(error)
        )
    except ValueError:
        # Pydantic error details can contain private answers.
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT,
            reason=INVALID_AUTHORED_CONTROLS,
            detail="Authored controls are invalid or bound to a different task and runtime",
        )
    if pair is not None:
        return None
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
    return None


def _bound_task(task: TaskSpec, row: RawRow) -> NormalizedTask | ImportRejection:
    reason = missing_environment(task)
    if reason is not None:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=NO_ENVIRONMENT, detail=f"{task.id}: {reason}")
    if grades_with_judge(task.grader):
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED, reason=JUDGE_GRADED, detail=f"{task.id}: grading needs an LLM judge"
        )
    rejection = _control_rejection(task, row.data)
    if rejection is not None:
        return rejection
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


TASKFORGE_CONTROLS = Controls(golden=reference_solution, authored=authored_pair)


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
            controls=TASKFORGE_CONTROLS,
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
