# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the stack-php retained pin onto its rebuilt grader image.

The declared retained release carries every row's actor and grader environment
as a Docker build context whose Dockerfile creates ``/app/autoload.php`` only
through a heredoc RUN — kaniko v1.24.0 silently skips heredoc RUN layers, so the
first rebuild's pinned image provably lacked the file and PHPUnit exited 3
before writing its reward (the 2026-12-01 acceptance failures). The fix-forward
rebuilt the same declared environment from a corrected context (the heredoc
re-expressed as ``COPY autoload.php /app/autoload.php``, byte-identical
411-byte autoload.php, buildkit-proven), republished the release onto the
digest-pinned image through the superseded-rewrite chain, and the acceptance
measured the repaired population.

This converter reproduces that repaired population from the declared pin's own
bytes: each row verifies against its recorded content hash, both environments
re-pin to the rebuilt image's digest, and the derived row identity replaces the
release's original id and source. Every other field is byte-identical to the
declared row — the republished head is the reference the qualification's
population must equal.
"""

import hashlib

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizationChange, NormalizedTask, RawRow

from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

TASK_SPEC_COLUMN = "task_spec"
TASK_SHA256_COLUMN = "task_sha256"
LOCATOR_COLUMN = "path"

REBUILT_IMAGE = (
    "ghcr.io/marin-community/rl-data-cohort-taskspec"
    "@sha256:602f81c76e1271f826976664983d45aafdac04dcf2e181da6be2fc6d165513e7"
)
"""The in-region rebuild of the cohort's one shared context (job
``atlas-stack-php-image-build-20261201b``): the digest-pinned image both the
actor and the grader environment re-pin onto."""

ENVIRONMENT_REPAIR_REASON = (
    "The declared build context's heredoc RUN layer is silently skipped by the kaniko "
    "builder, so the first rebuild's image lacked /app/autoload.php; both environments "
    "re-pin to the digest-pinned rebuild from the corrected context"
)


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get(LOCATOR_COLUMN)!r} carries no serialized TaskSpec")
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    recorded = row.data[TASK_SHA256_COLUMN]
    if digest != recorded:
        raise ValueError(f"row {row.data[LOCATOR_COLUMN]!r} differs from its recorded content hash {recorded}")
    original = TaskSpec.model_validate_json(serialized)
    if isinstance(original.grader, NoGrader):
        raise ValueError(f"taskspec repair requires an executable grader: {original.id}")
    actor = original.environment_requirements.model_copy(update={"docker_build": None, "docker_image": REBUILT_IMAGE})
    grader = original.grader
    if grader.environment is not None:
        grader = grader.model_copy(
            update={
                "environment": grader.environment.model_copy(
                    update={"docker_build": None, "docker_image": REBUILT_IMAGE}
                )
            }
        )
    repaired, identity = retarget_row_identity(
        original.model_copy(update={"environment_requirements": actor, "grader": grader}), row
    )
    return NormalizedTask(
        repaired,
        (
            *identity,
            NormalizationChange(
                field="environment_requirements",
                reason=ENVIRONMENT_REPAIR_REASON,
                original=original.environment_requirements.model_dump_json(),
                replacement=actor.model_dump_json(),
            ),
        ),
    )


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    # No oracle resources and no derived reference: the controls stage runs the
    # documented no-oracle control and static retention records the filtration.
    controls=Controls(),
)
