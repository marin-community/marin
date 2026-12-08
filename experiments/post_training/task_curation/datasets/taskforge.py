# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge releases: tasks that Taskforge authored, validated and accepted (marin#10152).

Each release row serializes one TaskSpec that Taskforge wrote. The converter keeps every
contract and binds the row's derived identity, recording the Taskforge task id and source it
replaces. Taskforge ran its simulated-shell tasks in ShellSim: they need a shell but declare no
environment, which curation cannot provision, so the converter rejects them. A task's authored
reference solution, in its ``oracle`` resources, is its golden control.
"""

import json

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import CONVERSATION_ANSWERS, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.controls import answer_reply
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
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

CONVERTER_VERSION = "1"
BUILD_PATH = "Taskforge"
FAMILY = "synthetic-cross-domain"
TAGS = ("rlvr", "synthetic", "taskforge")
IDENTITY_REASON = "release row identity replaces the Taskforge task identity"
NO_ENVIRONMENT = "no_declared_environment"

ORACLE_SOLVE_SCRIPT = "solution/solve.sh"
ORACLE_ANSWER_FILE = "solution/answer.txt"
STAGED_ORACLE_ANSWER = "/solution/answer.txt"
ORACLE_SOLVE_COMMAND = "bash /solution/solve.sh"


def _bound_task(task: TaskSpec, row: RawRow) -> NormalizedTask | ImportRejection:
    reason = missing_environment(task)
    if reason is not None:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason=NO_ENVIRONMENT, detail=f"{task.id}: {reason}")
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
    """A release row that serializes the lowered envelope: the task spec beside its machine shapes."""
    return _bound_task(LoweredSpec.from_document(json.loads(row.data[LOWERED_TASK_SPEC_COLUMN])).task, row)


def reference_solution(task: TaskSpec) -> ControlSubmission | None:
    """The task's authored reference solution as its golden submission, or ``None`` without one.

    The solve script writes a file- or state-graded task's submission. A reply-graded task submits
    its recorded answer, after its solve script runs when it has one; a verifyit grader receives the
    recorded answer directly.
    """
    oracle = {resource.path: resource for resource in task.resources.oracle}
    answer = oracle.get(ORACLE_ANSWER_FILE)
    if ORACLE_SOLVE_SCRIPT not in oracle:
        return None if answer is None else answer_reply(task, resource_bytes(answer).decode())
    if answer is None or task.answer_type not in CONVERSATION_ANSWERS:
        return OracleCommand(ORACLE_SOLVE_COMMAND)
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
