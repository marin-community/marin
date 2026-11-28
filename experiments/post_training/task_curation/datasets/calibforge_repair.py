# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned Calibforge rebuild with verifier resources at the staging root.

The pinned payload declares every verifier resource under a redundant ``tests/`` path
component (``tests/test.sh``), while the runtime installs verifier resources at
``/tests/<path>``: the grader's ``bash /tests/test.sh`` missed the script in every grading
machine built under the maintained contract (Mochi RL run .728: 742 of 787 sampled
trajectories failed with ``VerifierRuntimeError`` and exit 127). The repair strips the
redundant prefix — the official protocol bytes are unchanged — and rebinds the ingestion
identity for requalification with fresh controls.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizationChange, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

VERIFIER_TEST_PREFIX = "tests/"


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    if isinstance(original.grader, NoGrader) or not isinstance(original.grader, ScriptGrader):
        raise ValueError("Calibforge repair requires the executable script verifier grader")
    stripped = tuple(
        resource.model_copy(update={"path": resource.path.removeprefix(VERIFIER_TEST_PREFIX)})
        for resource in original.resources.verifier
    )
    repaired = original.model_copy(
        update={
            "id": row.id,
            "source": row.source,
            "resources": original.resources.model_copy(update={"verifier": stripped}),
        }
    )
    changes = [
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
    ]
    if any(resource.path != fixed.path for resource, fixed in zip(original.resources.verifier, stripped, strict=True)):
        changes.append(
            NormalizationChange(
                field="resources.verifier",
                reason=(
                    "Drop the redundant 'tests/' path component: the runtime installs verifier "
                    "resources at /tests/<path>, and the grader runs /tests/test.sh."
                ),
                original="Verifier resources were declared under tests/, staging them at /tests/tests/.",
                replacement="Verifier resources are declared at the staging root, staged at /tests/.",
            )
        )
    return NormalizedTask(repaired, tuple(changes))


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(),
)
