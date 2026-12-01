# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the forge-main campaign cohort with its own reference solutions as golden controls.

The cohort's rows carry every contract byte-identical, and each row declares its reference
solution in a dedicated ``oracle`` resource group (``solution/solve.sh`` and
``solution/answer.txt``). The 2026-11-29 drift re-verification excluded the source because its
controls derived no golden for five sampled rows — the rows always carried the oracles. The
binding keeps the row contracts (the taskspec repair's hash-verified pass-through) and declares
the source-owned golden: run the row's ``solve.sh`` and deliver its answer file when the oracle
script is present, otherwise submit the recorded answer as the reply — the campaign's own
reference-answer oracle command, the same route the calendar repair landed for reply-graded rows.
"""

from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.models import Controls, OracleCommand
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import (
    INGEST_CONVERTER as ROW_CONVERTER,
)
from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import (
    convert as keep_row_contracts,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding


def forge_golden(task):
    """Run the row's reference solution and deliver its answer file; else submit the answer."""
    oracle = task.resources.oracle
    if any(resource.path == "solution/solve.sh" for resource in oracle):
        return OracleCommand("bash /solution/solve.sh", answer_file=DEFAULT_OUTPUT)
    answer = next((resource for resource in oracle if resource.path == "solution/answer.txt"), None)
    if answer is None:
        return None
    return answer_reply(task, resource_bytes(answer).decode(errors="replace"))


INGEST_CONVERTER = RowConverterBinding(
    convert=keep_row_contracts,
    source_format=ROW_CONVERTER.source_format,
    task_format=ROW_CONVERTER.task_format,
    grader=ROW_CONVERTER.grader,
    controls=Controls(golden=forge_golden),
)
