# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the inferredbugs-sandboxes-verifier pin onto its rebuilt grader image.

The declared conversion release (``harbor-cohort-taskspec-v1`` pin) carries every
row's actor and grader environment as a Docker build context whose apt step the
Daytona backend cannot provision (the 2026-11-29 snapshot ruling), so the source
derives Excluded with a ``no-supported-backend`` claim. The repair chain built
that shared context in-region (``atlas-inferredbugs-image-build-20261201a``),
republished the retained release onto the digest-pinned image, and measured the
repaired population safe (the staged census recorded zero execution failures
across all 9,659 machine slots; acceptance
``atlas-inferredbugs-repair-accept-20261201a`` passed its sampled controls).

This converter reproduces that repaired population from the declared pin's own
bytes: each row verifies against its recorded content hash, both environments
re-pin to the built image's digest, and the derived row identity replaces the
release's original task id and source. Every field outside the environment
surface and the repair's own identity is byte-identical to the declared row —
the republished retained head is the reference the qualification's population
must equal. The populations carry no oracle resources and the conversion derives
no golden reference, so the controls stage runs the documented no-oracle
control per task and static retention records the population's No Oracle
filtration.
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
    "@sha256:774b8bf598fd8ff4dcb194f188fa1f4f12ce2c8e51fcd884e5c681ef9dd3a265"
)
"""The in-region build of the cohort's one shared context (job
``atlas-inferredbugs-image-build-20261201a``): the digest-pinned image both the
actor and the grader environment re-pin onto."""

ENVIRONMENT_REPAIR_REASON = (
    "The declared build context's apt step fails at snapshot provision (the 2026-11-29 "
    "coordinator ruling); both environments re-pin to the digest-pinned in-region rebuild "
    "of the same context"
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
