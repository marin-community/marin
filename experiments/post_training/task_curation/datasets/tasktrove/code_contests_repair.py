# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned code-contests retained release without inventing grader changes.

The exclusion claim's "only the first case is shown" is stale at the declared pin:
the retained release's 8,217 canonical TaskSpec rows publish their full case sets
(8,121 rows carry five or more verifier cases) and one digest-pinned image serves
every grader. The repair is a re-measure: verify each row's recorded content hash,
refuse any grader whose environment is not a digest-pinned image (the portability
premise — no package lock, no build context, nothing to rebind), and retarget the
row identity. The population carries no oracle solutions, so the controls stage
runs the documented no-oracle control per task.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    retarget_row_identity,
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned release row: verify its hash, keep its pinned grader, retarget identity."""
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get('path')!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    if digest != row.data[TASK_SHA256_COLUMN]:
        raise ValueError(
            f"row {row.data['path']!r} differs from its recorded content hash {row.data[TASK_SHA256_COLUMN]}"
        )
    original = TaskSpec.model_validate_json(serialized)
    grader = original.grader
    if not isinstance(grader, ScriptGrader) or grader.environment is None:
        raise ValueError("code-contests repair requires the shipped script grader and its environment")
    environment = grader.environment
    if environment.docker_image is None or environment.docker_build is not None or environment.packages_lock is not None:
        raise ValueError("the retained grader environment must be a digest-pinned image with no rebuild surface")
    repaired, changes = retarget_row_identity(original, row)
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    # The digest-pinned grader image is the release's own build; no environment is
    # rebuilt for the identity-only repair.
    grader=None,
    controls=EXECUTABLE_CONTROLS,
)
