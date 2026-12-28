# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove MultiChallenge: the next assistant turn of a conversation, graded by an LLM judge on the source's checklist.

Each archive's ``tests/judge.toml`` lists yes/no requirements that the source's RewardKit suite put
to a Together-hosted judge, passing a response only when every requirement held. The task asks
verifyit's checklist judge about each requirement separately, with the conversation
(``tests/conversation.txt``) as reference context, and scores the fraction met. The source's judge
configuration stays beside the grader for review. Verification cannot reach a judge endpoint, so the
source has no controls and its kept rows are admitted without them.

The ``vanilla-v3`` archive ships no ``conversation.txt``: its transcript and its one or two
requirements live inside ``tests/verifier_data.json``, and the reply context is the conversation
embedded in ``instruction.md``.

Ingestion applies one machine-generated repair per task (``multichallenge.repair``): criteria the
final user turn contradicts, or that cannot be graded consistently, are dropped; a task that depends
on absent history, or that keeps too few criteria, is rejected as a source defect.

Both upstream pins are declared here. The converted ``advanced-v4`` pin keeps a recipe so the
repaired release can be rebuilt; the ``vanilla-v3`` pin is inventory only, and both are deprecated
because the repaired 2026-12-27 releases supersede them.
"""

import json
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import GraderMachine, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizationChange, NormalizedTask, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.archives import (
    TASKTROVE_REPO,
    TASKTROVE_REVISION,
    TaskTroveConverter,
    tasktrove_source,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import VERIFIER_DATA, archive_file
from experiments.post_training.task_curation.datasets.tasktrove.judged import REWRITE_REASON, response_instruction
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repair import TaskRepair, apply_repair
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import (
    DEPRECATED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

CONFIG = "laion__nemotron-gym-multichallenge-advanced-v4"
VANILLA_CONFIG = "laion__nemotron-gym-multichallenge-vanilla-v3"
TASKTROVE_INPUT = SourceReference(
    TASKTROVE_REPO,
    TASKTROVE_REVISION,
    f"https://huggingface.co/datasets/{TASKTROVE_REPO}/tree/{TASKTROVE_REVISION}",
)
"""The pinned TaskTrove archive payload the vanilla pin declares as its dataset."""

CONTEXT_FILE = "conversation.txt"
CONVERSATION_FILE = "tests/conversation.txt"
"""The archive path of the advanced-v4 conversation the solver-visible prompt and the judge share."""
REQUIREMENT_MARKER = "\nRequirement:\n"
"""Separates each source criterion's instructions about RewardKit's attached files from the requirement itself."""
VERIFIER_REQUIREMENT_MARKER = "\n\nDoes the model's final response satisfy this criterion?\n\nCriterion: "
"""Separates a vanilla ``verifier_data.json`` criterion's conversation from the requirement it grades."""
EXPECTED_ANSWER_SUFFIX = "\n\nExpected answer: YES"
"""The verdict the vanilla source embedded in its single subjective criterion."""
CONVERSATION_PREFIX = "Given the following conversation:\n\n"
"""The preamble of every vanilla ``verifier_data.json`` criterion's conversation."""
BASE_TAGS = ("instruction-following", "multi-turn", "judge", "checklist", "nemotron")
VANILLA_TAGS = (*BASE_TAGS, "vanilla")
REPAIRED_TAG = "repaired"
PIPELINE_NAMES = {
    CONFIG: "tasktrove-multichallenge",
    VANILLA_CONFIG: "tasktrove-multichallenge-vanilla",
}

RUBRIC = """
Read the full persona and conversation; grade only the requested next response, not a historical turn.

Compare every hidden criterion with the public conversation and final user request, including earlier rules.

Preserve negated criterion polarity. The source passed a response only when every criterion held; this grader scores
the fraction of criteria met.

Reject conflicting required formats, absent context, and invented checklist conditions.

Judge availability is a verification limitation; no canonical response should be fabricated.
"""


def source_requirements(configuration: dict) -> tuple[str, ...]:
    """The requirement each ``[[criterion]]`` of a source ``judge.toml`` asks about."""
    descriptions = (criterion.get("description") for criterion in configuration.get("criterion", []))
    return tuple(
        description.rpartition(REQUIREMENT_MARKER)[2].strip() if isinstance(description, str) else ""
        for description in descriptions
    )


def vanilla_requirements(verifier_data: dict) -> tuple[str, ...]:
    """The requirement each ``verifier_data.json`` criterion grades, without its embedded conversation."""
    entries = verifier_data.get("criteria")
    if not isinstance(entries, list):
        return ()
    requirements = []
    for entry in entries:
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(content, str) or VERIFIER_REQUIREMENT_MARKER not in content:
            return ()
        requirement = content.split(VERIFIER_REQUIREMENT_MARKER, 1)[1]
        if EXPECTED_ANSWER_SUFFIX.strip() in requirement:
            requirement = requirement.rsplit(EXPECTED_ANSWER_SUFFIX.strip(), 1)[0]
        requirements.append(requirement.strip())
    return tuple(requirements)


def vanilla_conversation(verifier_data: dict) -> str:
    """The transcript the vanilla criteria embed, which the judge needs as reference context."""
    entries = verifier_data.get("criteria")
    first = entries[0] if isinstance(entries, list) and entries else None
    content = first.get("content") if isinstance(first, dict) else None
    if not isinstance(content, str) or not content.startswith(CONVERSATION_PREFIX):
        raise ValueError("vanilla verifier_data.json holds no conversation-prefixed criterion")
    return content.removeprefix(CONVERSATION_PREFIX).split(VERIFIER_REQUIREMENT_MARKER, 1)[0]


@dataclass(frozen=True)
class TaskMaterial:
    """One archive row's conversation, hidden checklist and source judge files."""

    config: str
    path: str
    instruction: str
    conversation: str
    criteria: tuple[str, ...]
    judge_toml: bytes
    verifier_data: bytes | None


def advanced_layout(data: Mapping, judge_toml: bytes) -> tuple[tuple[str, ...], str] | ImportRejection:
    """The advanced-v4 checklist and its solver-visible transcript, from ``judge.toml`` and ``conversation.txt``."""
    conversation = archive_file(data, CONVERSATION_FILE)
    if conversation is None:
        return unsupported("missing_conversation", "The source conversation.txt is required")
    try:
        configuration = tomllib.loads(judge_toml.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        return source_defect("malformed_judge_config", f"judge.toml does not parse: {type(error).__name__}")
    return source_requirements(configuration), conversation.decode("utf-8", "replace")


def vanilla_layout(data: Mapping, judge_toml: bytes) -> tuple[tuple[str, ...], str] | ImportRejection:
    """The vanilla-v3 checklist and transcript, both embedded in ``verifier_data.json``."""
    verifier_data = data.get("verifier_data")
    if not isinstance(verifier_data, dict) or archive_file(data, VERIFIER_DATA) is None:
        return unsupported("missing_judge_data", "The vanilla verifier_data.json is required")
    try:
        return vanilla_requirements(verifier_data), vanilla_conversation(verifier_data)
    except ValueError as error:
        return source_defect("malformed_judge_data", str(error))


LAYOUTS: dict[str, Callable[[Mapping, bytes], tuple[tuple[str, ...], str] | ImportRejection]] = {
    CONFIG: advanced_layout,
    VANILLA_CONFIG: vanilla_layout,
}
"""Each config's archive reader: its checklist and the transcript the judge shares with the solver."""


def task_material(data: Mapping, config: str) -> TaskMaterial | ImportRejection:
    """Read one archive row into the conversation, checklist and judge files the repair and the task share."""
    judge_toml = archive_file(data, "tests/judge.toml")
    if judge_toml is None:
        return unsupported("missing_judge_config", "The source judge.toml is required")
    layout = LAYOUTS.get(config)
    if layout is None:
        raise ValueError(f"Unknown MultiChallenge config: {config}")
    read = layout(data, judge_toml)
    if isinstance(read, ImportRejection):
        return read
    criteria, transcript = read
    if not criteria or not all(criteria):
        return source_defect("empty_criteria", "The source provides no complete checklist criteria")
    instruction = data["instruction"]
    if not instruction.strip():
        return source_defect("missing_instruction", "Public instruction is required")
    return TaskMaterial(
        config=config,
        path=data["path"],
        instruction=instruction,
        conversation=transcript,
        criteria=criteria,
        judge_toml=judge_toml,
        verifier_data=archive_file(data, VERIFIER_DATA),
    )


def _repaired_conversion(
    task: TaskSpec,
    material: TaskMaterial,
    repair: TaskRepair | None,
) -> TaskSpec | NormalizedTask:
    """Record the dropped criteria as a normalization change beside the instruction rewrite."""
    converted = rewritten_task(task, original=material.instruction, reason=REWRITE_REASON)
    if repair is None or repair.discarded:
        return converted
    change = NormalizationChange(
        field="criteria",
        reason=f"{repair.pattern.value}: {repair.reason}",
        original=json.dumps(list(repair.before), ensure_ascii=False),
        replacement=json.dumps(list(repair.after), ensure_ascii=False),
    )
    if isinstance(converted, NormalizedTask):
        return NormalizedTask(converted.task, (*converted.changes, change))
    return NormalizedTask(converted, (change,))


def convert_multichallenge(
    row: RawRow,
    context: ConversionContext,
    *,
    config: str,
    repairs: Mapping[str, TaskRepair] | None = None,
) -> TaskSpec | NormalizedTask | ImportRejection:
    """Convert one MultiChallenge archive row, applying the task's recorded repair."""
    material = task_material(row.data, config)
    if isinstance(material, ImportRejection):
        return material
    repair = repairs.get(material.path) if repairs else None
    criteria = apply_repair(material.criteria, repair)
    if criteria is None:
        assert repair is not None
        return source_defect(
            repair.action.value,
            f"{repair.pattern.value}: {repair.reason}",
        )
    resources = [
        inline_resource(CONTEXT_FILE, material.conversation.encode()),
        inline_resource("source/judge.toml", material.judge_toml),
    ]
    if material.verifier_data is not None:
        resources.append(inline_resource("source/verifier_data.json", material.verifier_data))
    package = verifyit_package(
        JudgeSpec(criteria=criteria, context=CONTEXT_FILE, rubric=RUBRIC_CHECKLIST),
        tuple(resources),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    prompt = TextMessage(role="user", content=response_instruction(material.instruction))
    task = conversation_task(row, events=(prompt,), package=package)
    tags = list(VANILLA_TAGS if material.config == VANILLA_CONFIG else BASE_TAGS)
    if repair is not None:
        tags.append(REPAIRED_TAG)
    task = task.model_copy(update={"tags": tuple(tags)})
    return _repaired_conversion(task, material, repair)


def converter(config: str, repairs: Mapping[str, TaskRepair] | None = None) -> TaskTroveConverter:
    """The archive converter for one MultiChallenge config with its recorded repairs."""
    return TaskTroveConverter(config, partial(convert_multichallenge, config=config, repairs=repairs))


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=CONFIG,
                upstream_name="laion/nemotron-gym-multichallenge-advanced-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="llm-judge-freeform",
                tags=("agentic", "multi-turn", DEPRECATED_TAG),
                notes=(
                    "Superseded by the repaired 2026-12-27 release, which drops the criteria the final user "
                    "turn contradicts or cannot grade and discards tasks that depend on absent history. "
                    "This converter remains for rebuilding the repaired release."
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
            ),
            config=CurationRecipe(
                name=PIPELINE_NAMES[CONFIG],
                source=tasktrove_source(CONFIG),
                convert=converter(CONFIG),
                version="2",
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                grader=GRADER_PACKAGES,
            ),
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=VANILLA_CONFIG,
                upstream_name="laion/nemotron-gym-multichallenge-vanilla-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="llm-judge-freeform",
                tags=("agentic", "multi-turn", DEPRECATED_TAG),
                notes=(
                    "Superseded by the repaired 2026-12-27 release, which drops the criterion the final user "
                    "turn contradicts or cannot grade. The single subjective criterion embedded "
                    "'Expected answer: YES' in the judge prompt. Declared as inventory: converting the "
                    "release runs through the repaired cohort, so the upstream pin has no separate recipe."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
    ]
