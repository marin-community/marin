# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned Terminal-Pivot oracle release with an executable grader environment.

The frozen reply tasks grade through a script grader whose environment carries only a
recorded package lock — no registry image and no build context — so image backends
(the drift receipts' control attempts, and the Daytona machines the source trains on)
refuse it. The repair rebinds the grader environment to the campaigns' own
``TERMINUS_GRADER_PACKAGES`` as built in-region by the maintained pipeline: the same
declared packages, resolved to a digest-pinned image, so ``lock_satisfied_by_image``
binds on every backend. The reply tasks' undeclared actor machine stays as shipped —
the original oracle runs in the grader's own workspace — and the campaigns' own golden
controls (the reference-answer oracle command) stay declared, so the re-verification
packet carries the oracle delivery contract the drifted bindings lacked.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import NormalizationChange, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import TERMINUS_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.terminus_pivot import CONTROLS as TERMINUS_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

REPAIR_REASON = (
    "The frozen grader environment carries only a recorded package lock; rebind the campaigns' own "
    "grader packages as the pipeline's built in-region image"
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned release row: verify its hash, rebind the grader environment, retarget identity."""
    serialized = row.data["task_spec"]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get('path')!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    if digest != row.data["task_sha256"]:
        raise ValueError(f"row {row.data['path']!r} differs from its recorded content hash")
    original = TaskSpec.model_validate_json(serialized)
    grader = original.grader
    if not isinstance(grader, ScriptGrader) or grader.environment is None:
        raise ValueError("terminal pivot repair requires the shipped script grader and its environment")
    environment = required_grader_environment(context)
    repaired = original.model_copy(update={"grader": grader.model_copy(update={"environment": environment})})
    repaired, identity = retarget_row_identity(repaired, row)
    changes = (
        *identity,
        NormalizationChange(
            field="grader.environment",
            reason=REPAIR_REASON,
            original=grader.environment.model_dump_json(),
            replacement=environment.model_dump_json(),
        ),
    )
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=TERMINUS_GRADER_PACKAGES,
    controls=TERMINUS_CONTROLS,
)
