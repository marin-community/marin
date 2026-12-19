# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove calendar sources: schedule a conversation's events and return the final calendar as JSON.

The archive's verifier (``tests/verifier.py``, run by ``tests/test.sh``) accepts any schedule that
meets the final event constraints. It needs only the Python standard library (the source ran it in
``python:3.11-slim``), so it runs with the grader packages (``GRADER_PACKAGES``), changed only in
its event-name comparison (below). The archive asks for the calendar in ``/app/answer.txt``; the task
asks for it in the reply, which the runtime writes to that file for the verifier. The task declares a
JSON value answer, so the runtime asks for the list alone: the verifier scores 0 for a list that has
prose around it and no Markdown fence. A source witness (``solution/answer.json``) is the golden control;
an archive whose witness is not a nonempty JSON list of events is a source defect.

The archived verifier compares event names after NFC and whitespace folding only. The source's synthetic
conversations spell one name with a non-breaking hyphen (U+2011) in one turn and an ASCII hyphen or another case
in the next, and the expected name follows the synthetic turn, so a correct schedule fails on the spelling. The
converter also folds Unicode dashes and case in the verifier's name comparison.
"""

import base64
import json
from dataclasses import replace
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.delivery import rewritten_task
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    JsonValueAnswer,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
    Reply,
)
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter, tasktrove_source
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    VERIFIER_DATA,
    archive_file,
    archive_resources,
    archive_script_grader,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

WITNESS_PATH = "solution/answer.json"
VERIFIER = "tests/verifier.py"
GRADER_FILES = (VERIFIER, VERIFIER_DATA)
NAME_NORMALIZATION = (
    '    normalized = " ".join(unicodedata.normalize("NFC", value).split())\n',
    '    normalized = " ".join(\n'
    '        re.sub(r"[\\u2010-\\u2015\\u2212]", "-", unicodedata.normalize("NFC", value)).casefold().split()\n'
    "    )\n",
)
"""The archived verifier's event-name normalization, and its replacement that also folds Unicode dashes to an
ASCII hyphen and folds case."""
DELIVERY = (
    "write your final calendar as a JSON list to `/app/answer.txt`",
    "return your final calendar as a JSON list in the assistant response",
)
REWRITE_REASON = "Adapt final calendar file delivery to the assistant response"

CALENDAR_RUBRIC = """
Read the complete source conversation, including rescheduling, removals, and unrelated messages. The task requests the
final schedule as JSON; it does not supply interactive calendar tools.

Compare every hidden expected event with the user requests: IDs, names, durations, permanent constraints, working
hours, removed events, and whether a schedule remains feasible.

Check that all events fit their allowed windows without overlap. A source oracle may be wrong; the existence of one
valid schedule does not establish agreement with the conversation.

Any schedule satisfying the actual final-state contract is acceptable. Different valid start times are not reference
conflicts. Before means ending at or before, and after means starting at or after, the named time.

Flag contradictory or absent inputs rather than inventing exceptions, durations, dates, attendees, or a tool
environment. Distinguish the source's final-schedule task from a full agent episode.
"""

IF_CALENDAR_RUBRIC = """
Read the complete conversation and derive the final state after additions, updates, removals, and refusals.

Compare event IDs, names, durations, windows, permanent constraints, and working hours with the hidden data.

Check that every required event fits its allowed window without overlaps; do not invent exceptions.

The contract accepts any feasible final schedule. Different valid times are not reference conflicts.

Before constrains event end and after constrains event start; compare these meanings with the wording.

A source witness proves only grader compatibility; missing witness controls imply verification uncertainty.

This requests a final JSON calendar, not an interactive tool episode; flag contradictory delivery promises.
"""


def calendar_defect(expected_events: Any) -> str | None:
    """Why the expected events cannot describe a calendar, or ``None`` when they can."""
    if not isinstance(expected_events, dict) or not expected_events:
        return "Expected nonempty event constraints"
    for key, event in expected_events.items():
        try:
            int(key)
        except (ValueError, TypeError) as error:
            return str(error)
        duration = event.get("duration") if isinstance(event, dict) else None
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            return f"Malformed calendar event {key}"
    return None


def witness_defect(witness: bytes | None) -> str | None:
    """Why a source witness cannot be a final calendar, or ``None`` when it can or is absent."""
    if witness is None:
        return None
    try:
        events = json.loads(witness)
    except ValueError as error:
        return f"Witness is not JSON: {error}"
    if not isinstance(events, list) or not events or not all(isinstance(event, dict) for event in events):
        return "Witness must be a nonempty JSON list of events"
    return None


def name_folding_verifier(source: bytes) -> bytes | None:
    """The archived verifier with dash- and case-folded name comparison, or ``None`` for an unknown verifier."""
    original, folded = NAME_NORMALIZATION
    text = source.decode()
    if text.count(original) != 1 or "import re\n" not in text:
        return None
    return text.replace(original, folded).encode()


def convert_calendar(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    instruction, data = row.data["instruction"], row.data.get("verifier_data")
    if not instruction.strip() or not isinstance(data, dict):
        return source_defect("missing_input", "Instruction and calendar verifier data are required")
    defect = calendar_defect(data.get("expected_events"))
    if defect is not None:
        return source_defect("invalid_calendar", defect)
    defect = witness_defect(archive_file(row.data, WITNESS_PATH))
    if defect is not None:
        return source_defect("invalid_witness", defect)
    grader = archive_script_grader(
        row.data, required=GRADER_FILES, environment=required_grader_environment(context), answer_path=DEFAULT_OUTPUT
    )
    if isinstance(grader, ImportRejection):
        return grader
    verifier = archive_file(row.data, VERIFIER)
    assert verifier is not None
    folded = name_folding_verifier(verifier)
    if folded is None:
        return unsupported("unsupported_calendar_verifier", "The archived verifier's name comparison is not recognized")
    files = {**row.data["files"], VERIFIER: base64.b64encode(folded).decode()}
    task = TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction.replace(*DELIVERY)),)),
        environment_requirements=EnvironmentRequirements(),
        resources=archive_resources({**row.data, "files": files}),
        answer_type=AnswerType.JSON,
        answer_format=JsonValueAnswer(),
        grader=grader,
        tags=("tool-use", "calendar", "scheduling", "state-tracking", "nemotron"),
    )
    return rewritten_task(task, original=instruction, reason=REWRITE_REASON)


def witness_text(task: TaskSpec) -> str | None:
    witness = next((resource for resource in task.resources.oracle if resource.path == WITNESS_PATH), None)
    return None if witness is None else resource_bytes(witness).decode(errors="replace")


def calendar_golden(task: TaskSpec) -> Reply | None:
    """The source witness schedule, when the archive ships one."""
    witness = witness_text(task)
    return None if witness is None else answer_reply(task, witness)


def sources() -> list[RlDataSource[CurationRecipe]]:
    sources = (
        (
            "tasktrove-calendar",
            "laion__nemotron-gym-agent-calendar-v2",
            CALENDAR_RUBRIC,
            SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-agent-calendar-v2",
                upstream_name="laion/nemotron-gym-agent-calendar-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="tool-use",
                tags=("agentic", "multi-turn"),
                notes="Deterministic schedule check. Templated; dedupe against calendar-v3.",
            ),
        ),
        (
            "tasktrove-if_calendar",
            "laion__nemotron-gym-instruction-following-calendar-v3",
            IF_CALENDAR_RUBRIC,
            SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-instruction-following-calendar-v3",
                upstream_name="laion/nemotron-gym-instruction-following-calendar-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn"),
                notes=(
                    "Deterministic overlap and constraint check. Synthetic and templated; dedupe against "
                    "agent-calendar-v2."
                ),
            ),
        ),
    )
    return [
        RlDataSource(
            info=replace(info, task_format=TaskFormat.TASKCOMPENDIUM),
            pipeline=process_rows,
            config=CurationRecipe(
                name=name,
                source=tasktrove_source(config),
                convert=TaskTroveConverter(config, convert_calendar),
                version="4",
                intended_use=IntendedUse.TRAIN,
                rubric=rubric,
                controls=Controls(golden=calendar_golden),
                grader=GRADER_PACKAGES,
            ),
        )
        for name, config, rubric, info in sources
    ]
