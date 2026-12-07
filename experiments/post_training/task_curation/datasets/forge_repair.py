# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the forge-main campaign cohort with its own reference solutions as golden controls.

The cohort's rows carry every contract byte-identical, and each row declares its reference
solution in a dedicated ``oracle`` resource group: ``solution/solve.sh`` rewrites the control's
workspace files at their authored locations, and ``solution/answer.txt`` carries its reply where
the grader reads the reply (the release's own declared delivery contract,
``experiments.post_training.task_curation.forge_controls``). The 2026-11-29 drift re-verification
excluded the source because its controls derived no golden for five sampled rows — the rows always
carried the oracles — and the first repair binding hardcoded the verifyit answer path, which no
authored solve.sh writes. The binding follows the cohort's per-shape contract: a reply-graded row
runs its solve script and submits the recorded answer file (or, for the in-process verifyit
graders, submits the recorded answer as the reply), a workspace-graded row lets the solve script's
captured files be the submission, and a row without a solve script submits its recorded answer.
"""

from taskcompendium.models import AnswerType, VerifyitGrader
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.models import Controls, OracleCommand
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import (
    INGEST_CONVERTER as ROW_CONVERTER,
)
from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import (
    convert as keep_row_contracts,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

ORACLE_SOLVE_SCRIPT = "solution/solve.sh"
ORACLE_ANSWER_FILE = "solution/answer.txt"
STAGED_ORACLE_ANSWER = "/solution/answer.txt"
ORACLE_SOLVE_COMMAND = "bash /solution/solve.sh"

# The cohort's reply-graded shapes: the grader reads the reply, so the golden submits the
# recorded answer. Every other shape grades the solve script's captured workspace files.
REPLY_ANSWER_TYPES = frozenset({AnswerType.TEXT, AnswerType.NUMBER, AnswerType.JSON})


def forge_golden(task):
    """The row's own golden: run its solve script and deliver the recorded answer or files."""
    oracle = task.resources.oracle
    solve = any(resource.path == ORACLE_SOLVE_SCRIPT for resource in oracle)
    answer = next((resource for resource in oracle if resource.path == ORACLE_ANSWER_FILE), None)
    if not solve and answer is None:
        return None
    reply_graded = answer is not None and task.answer_type in REPLY_ANSWER_TYPES
    if not solve:
        # A row without a solve script carries its reply only.
        return answer_reply(task, resource_bytes(answer).decode(errors="replace"))
    if reply_graded and isinstance(task.grader, VerifyitGrader):
        # The verifyit grader grades in process, where an OracleCommand has no sandbox.
        return answer_reply(task, resource_bytes(answer).decode(errors="replace"))
    if reply_graded:
        return OracleCommand(ORACLE_SOLVE_COMMAND, answer_file=STAGED_ORACLE_ANSWER)
    return OracleCommand(ORACLE_SOLVE_COMMAND, answer_file=None)


INGEST_CONVERTER = RowConverterBinding(
    convert=keep_row_contracts,
    source_format=ROW_CONVERTER.source_format,
    task_format=ROW_CONVERTER.task_format,
    grader=ROW_CONVERTER.grader,
    controls=Controls(golden=forge_golden),
)
