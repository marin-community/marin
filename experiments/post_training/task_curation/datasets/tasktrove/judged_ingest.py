# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The judged TaskTrove intake binding for the maintained ingest flow.

The binding replays the judged recipe's own conversion — the archive unpack, the
reviewed-defect gate, the environment-fidelity checks and ``convert_judged`` with
the re-declared served substitute judge (the source-judge-substitution ruling
2026-11-23, applied 2026-11-30) — so the intake conversion matches the maintained
declaration recipe row by row. The judged rows carry no oracle solutions and no
gold answers: their control arm is the empty-submission negative control through
the served judge, and the population retains statically under the no-oracle policy.
"""

from dataclasses import replace
from functools import partial

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, Converter, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.datasets.tasktrove.judged import (
    SUBSTITUTED_JUDGE_SOURCES,
    convert_judged,
    substituted_judge_spec,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding


def _unpacked(convert: Converter) -> Converter:
    """Convert through the judged recipe after unpacking the archived Harbor task row."""

    def convert_row(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
        decoded = unpack_task_binary(dict(row.data), context)
        return convert(replace(row, data=decoded), context)

    return convert_row


def judged_ingest_binding(config: str) -> RowConverterBinding:
    """The ingest binding for one judged TaskTrove config, on the substituted served judge."""
    assert config in SUBSTITUTED_JUDGE_SOURCES, f"{config} is not a substituted-judge judged source"
    return RowConverterBinding(
        convert=_unpacked(TaskTroveConverter(config, partial(convert_judged, judge=substituted_judge_spec()))),
        source_format=SourceFormat.PARQUET,
        task_format=TaskFormat.TASKSPEC,
        # The re-declared judge rides the task's verifyit package; the flow supplies the
        # served judge connection, so no grader image is built or named here.
        grader=None,
        controls=Controls(),
    )
