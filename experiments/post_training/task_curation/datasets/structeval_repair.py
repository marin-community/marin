# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned StructEval retained TaskSpecs for their eval lexical receipt.

The exclusion claim is the missing EVAL lexical measurement at the current release pin: the
release's own receipt binds the upstream dataset identity, not the release the catalog declares.
The repair retains every task contract, rebinds the ingestion identity, and lets the pipeline's
lexical stage measure the frozen evaluation corpus at this pin.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizationChange, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    if isinstance(original.grader, NoGrader):
        raise ValueError("StructEval repair requires the official non-renderable evaluator grader")
    repaired = original.model_copy(update={"id": row.id, "source": row.source})
    changes = tuple(
        NormalizationChange(
            field=name,
            reason="Requalification at the pinned Atlas input through the maintained repair workflow",
            original=before,
            replacement=after,
        )
        for name, before, after in (
            ("id", original.id, repaired.id),
            ("source", original.source.model_dump_json(), repaired.source.model_dump_json()),
        )
        if before != after
    )
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(),
)
