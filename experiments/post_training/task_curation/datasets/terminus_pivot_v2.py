# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Filter the pinned Terminal-Pivot v1 tasks and grade progress with a next-action judge."""

import hashlib
import json

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    FinalAction,
    FunctionDefinition,
    GraderMachine,
    ReasoningMarkupPolicy,
    ResourceGroups,
    Source,
    TaskSpec,
)
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.terminus_action_judge import (
    HISTORY_RESOURCE,
    judge_spec,
    terminal_history,
)
from experiments.post_training.task_curation.datasets.terminus_pivot import DATASET as V1_DATASET
from experiments.post_training.task_curation.datasets.terminus_pivot import FAMILY
from experiments.post_training.task_curation.datasets.terminus_pivot import REVISION as V1_REVISION
from experiments.post_training.task_curation.datasets.terminus_pivot_filters import drop_reason, reference_action
from experiments.post_training.task_curation.datasets.terminus_schemas import TERMINUS_2_SCHEMA
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

DATASET = "open-athena/atlas-terminal-pivot-oracle-20261115-v1"
REVISION = "749601f48a75f03d4068e5d2106ffed706f5fec7"
UPSTREAM = SourceReference(
    V1_DATASET,
    V1_REVISION,
    f"https://huggingface.co/datasets/{V1_DATASET}/tree/{V1_REVISION}",
)
VARIANT = "v2"
VERSION = "2026.12.02.1"
GRADER_VERSION = "terminus-action-judge-v2"

NEXT_ACTION_TOOL = FunctionDefinition(
    name="next_action",
    description=(
        "Submit the next terminal action batch: your analysis, plan, the commands (keystrokes) to "
        "send, and whether the task is complete afterwards."
    ),
    parameters=TERMINUS_2_SCHEMA,
)

TERMINUS_RUBRIC = """Judge whether the candidate is a correct, progress-making next action toward the terminal task,
judged from the visible history, with the recorded teacher action as evidence. Equivalent alternatives pass; waits
when the teacher acted, unsafe or destructive commands, unsupported completion declarations, copied hidden content,
and replies without a parsable action fail. Transport, parse and ambiguity failures fail closed."""


def regraded_task(
    task: TaskSpec, context: ConversionContext, *, task_id: str | None = None, source: Source | None = None
) -> TaskSpec:
    """The v2 task: same pivot, judge grader, next_action answer contract.

    The row's supplied identity is retained by default; a release mint may name the
    pinned task id and upstream locator it wants the payload to carry.
    """
    reference = reference_action(task)
    package = verifyit_package(
        judge_spec(task.context, reference),
        resources=(inline_resource(HISTORY_RESOURCE, terminal_history(task.context.events).encode("utf-8")),),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    return TaskSpec(
        id=task_id or task.id,
        source=source or task.source,
        context=task.context,
        environment_requirements=task.environment_requirements,
        final_tools=(NEXT_ACTION_TOOL,),
        interaction_tools=(),
        tool_bindings={},
        output_paths=(),
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(require_call=False, max_calls=1),
        grader=package.grader,
        reasoning_markup=ReasoningMarkupPolicy.GRADE,
        resources=ResourceGroups(verifier=package.resources, oracle=task.resources.oracle),
        tags=("judge", "terminal-action", GRADER_VERSION),
        labels={**task.labels, "grader_version": GRADER_VERSION, "pivot_variant": VARIANT},
    )


def decode_pinned_task(serialized: str) -> TaskSpec:
    """Decode a pinned schema-0.30 TaskSpec, dropping its recorded-null 0.30-only fields."""
    payload = json.loads(serialized)
    for field in ("execution_requirements", "integrity_contract"):
        if payload.get(field) is None:
            payload.pop(field, None)
    return TaskSpec.model_validate(payload)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Reject a row whose hash or pivot a v2 filter refuses; otherwise regrade it with the judge."""
    serialized = row.data.get("task_spec")
    if not isinstance(serialized, str):
        return unsupported("missing_task_spec", f"row {row.id} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    if digest != row.data.get("task_sha256"):
        return source_defect("row_hash_mismatch", f"row {row.id} differs from its recorded content hash")
    task = decode_pinned_task(serialized)
    reason = drop_reason(task)
    if reason is not None:
        return unsupported(f"filtered_{reason}", f"The v2 {reason} filter drops this pivot point")
    return NormalizedTask(regraded_task(task, context, task_id=row.id, source=row.source), ())


def golden_reply(task: TaskSpec):
    """The control gold: the reference action itself, as the assistant's final reply."""
    return answer_reply(task, json.dumps(reference_action(task), ensure_ascii=False))


def negative_reply(task: TaskSpec):
    """The control negative: a pure wait when the teacher acted, which must score zero."""
    wait = {"analysis": "Waiting for the running command.", "plan": "Wait.", "commands": [], "task_complete": False}
    return answer_reply(task, json.dumps(wait, ensure_ascii=False))


CONTROLS = Controls(golden=golden_reply, negative=negative_reply)


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NEMOTRON,
                upstream_dataset=UPSTREAM.name,
                upstream_name="Nemotron-RL-Agentic-Terminal-Pivot-v1 · v2",
                build_path="NeMo terminal pivot repair",
                variant=VARIANT,
                family=FAMILY,
                tags=("license:cc-by-4.0", "judge"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=UPSTREAM.url,
                dataset=SourceReference(DATASET, REVISION, f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}"),
                notes=(
                    "Repairs the v1 pivot source: filters wait/leak/degenerate pivots (DROPPED.md) and "
                    "replaces the 0.9 keystroke-similarity grader with the standing Together GLM "
                    "terminal-action judge (calibrated; see the judge-calibration receipt). "
                    "The end-state check is infeasible: the release ships no container or replayable "
                    "prefix for any pivot."
                ),
            ),
            config=CurationRecipe(
                name="nemotron-terminal-pivot-v2",
                version=VERSION,
                source=HfSource(DATASET, REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
                convert=convert,
                intended_use=IntendedUse.TRAIN,
                grader=GRADER_PACKAGES,
                controls=CONTROLS,
                rubric=TERMINUS_RUBRIC,
            ),
            pipeline=process_rows,
        )
    ]
