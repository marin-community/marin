# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert a pinned native Harbor population into executable TaskSpecs.

The ``not-taskspec-converted`` exclusion reason clears with a verified TaskSpec
conversion receipt at the admitted pin (ruling 2026-11-24). This is the
``atlas-repair`` converter module for the native-cohort lane: each row of the
declared pin's ``tasks.parquet`` carries a serialized native-import TaskSpec
whose grader is the Harbor trial boundary (``NoGrader``) and whose package
bytes (``task.toml``, ``tests/``, ``environment/``) ride in the verifier
resources. ``repair_native_package_row`` re-expresses that package as the
executable script grader the rollout serves, through the maintained
harbor→cohort converter, and digest-pins every external Dockerfile ``FROM``
base first so the declared build context resolves to immutable images
(ruling 2026-11-26: a base tag that no longer exists upstream is a typed
per-row exclusion, never a substitute image).

A row the cohort converter cannot express faithfully (Windows environment, a
separate verifier with its own image, a non-native package) is a typed
``source_defect`` rejection with its evidence, never a silent rewrite. The
population's declared counts, census and controls are measured downstream by
the repair chain on exactly what converts.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.answers import source_defect
from taskcompendium.identity import task_spec_sha256
from taskcompendium.models import (
    AnswerType,
    DockerBuildExecution,
    TaskSpec,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.calibration_inventory import (
    CALIBRATION_SOLUTION_BLOCKER,
    task_blockers,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.harbor_cohort_conversion import (
    CohortConversionRejected,
    convert_cohort_task,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)
from experiments.post_training.task_curation.native_source_conversion import (
    BasePinMissing,
    BasePinRejected,
    pin_package_dockerfile,
)

BASE_IMAGE_MISSING = "base_image_missing"
BASE_IMAGE_UNRESOLVED = "base_image_unresolved"
STATIC_BLOCKERS_REMAIN = "static_blockers_remain"
HARBOR_COHORT_REJECTED = "harbor_cohort_rejected"
UNEXPECTED_ANSWER_TYPE = "unexpected_answer_type"

SUSPENDED_BLOCKERS = frozenset({CALIBRATION_SOLUTION_BLOCKER})
"""The calibration-era marker the current static-retention ruling suspends: a no-oracle
task is retained and proves its grader fails closed through the noop control, so its
missing solution is not a conversion blocker (the maintained static-retention
convention subtracts the same marker)."""


def pin_native_package(package: TaskSpec) -> TaskSpec | ImportRejection:
    """Digest-pin the package's external Dockerfile bases, or reject the row typed."""
    try:
        pinned, _pins = pin_package_dockerfile(package)
    except BasePinMissing as error:
        return source_defect(BASE_IMAGE_MISSING, str(error))
    except BasePinRejected as error:
        return source_defect(BASE_IMAGE_UNRESOLVED, str(error))
    native_blockers = task_blockers(pinned) - SUSPENDED_BLOCKERS
    if native_blockers:
        return source_defect(
            STATIC_BLOCKERS_REMAIN,
            f"{pinned.id}: static blockers remain after base pinning: {sorted(native_blockers)}",
        )
    return pinned


def repair_native_package_row(
    row: RawRow,
    package: TaskSpec,
    *,
    change_reason: str,
) -> NormalizedTask | ImportRejection:
    """One native package row through the maintained executable-TaskSpec repair chain.

    Digest-pin the package's Dockerfile bases, re-express its verifier as the
    executable script grader through the maintained harbor→cohort converter,
    refuse any static blocker the conversion leaves behind, and retarget the
    task identity to the pipeline row. ``change_reason`` records the lane's
    provenance on the id/source normalization changes.
    """
    pinned = pin_native_package(package)
    if isinstance(pinned, ImportRejection):
        return pinned
    try:
        outcome = convert_cohort_task(pinned, input_task_sha256=task_spec_sha256(pinned))
    except CohortConversionRejected as error:
        return source_defect(HARBOR_COHORT_REJECTED, str(error))
    if outcome.task.answer_type not in (AnswerType.WORKSPACE_STATE, AnswerType.TEXT):
        return source_defect(
            UNEXPECTED_ANSWER_TYPE,
            f"{pinned.id}: the cohort conversion produced answer type {outcome.task.answer_type}",
        )
    converted_blockers = task_blockers(outcome.task, docker_build=DockerBuildExecution.DECLARATIVE)
    if converted_blockers - SUSPENDED_BLOCKERS:
        return source_defect(
            STATIC_BLOCKERS_REMAIN,
            f"{pinned.id}: static blockers remain on the converted task: "
            f"{sorted(converted_blockers - SUSPENDED_BLOCKERS)}",
        )
    repaired, changes = retarget_row_identity(outcome.task, row, reason=change_reason)
    return NormalizedTask(repaired, changes)


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert one native-cohort row into an executable TaskSpec, or reject it typed."""
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    return repair_native_package_row(
        row,
        original,
        change_reason="Executable TaskSpec repair at the pinned Atlas input through the maintained repair workflow",
    )


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
