# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert a pinned native Harbor population into executable TaskSpecs.

The ``not-taskspec-converted`` exclusion reason clears with a verified TaskSpec
conversion receipt at the admitted pin (ruling 2026-11-24). This is the
``atlas-repair`` converter module for the native-cohort lane: each row of the
declared pin's ``tasks.parquet`` carries a serialized native-import TaskSpec
whose grader is the Harbor trial boundary (``NoGrader``) and whose package
bytes (``task.toml``, ``tests/``, ``environment/``) ride in the verifier
resources. The row converter re-expresses that package as the executable
script grader the rollout serves, through the maintained harbor→cohort
converter, and digest-pins every external Dockerfile ``FROM`` base first so
the declared build context resolves to immutable images (ruling 2026-11-26:
a base tag that no longer exists upstream is a typed per-row exclusion, never
a substitute image).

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
    NormalizationChange,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.calibration_inventory import task_blockers
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.harbor_cohort_conversion import (
    CohortConversionRejected,
    convert_cohort_task,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding
from experiments.post_training.task_curation.native_source_conversion import (
    BasePinMissing,
    BasePinRejected,
    pin_package_dockerfile,
)


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert one native-cohort row into an executable TaskSpec, or reject it typed."""
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    try:
        pinned, _pins = pin_package_dockerfile(original)
    except BasePinMissing as error:
        return source_defect("base_image_missing", str(error))
    except BasePinRejected as error:
        return source_defect("base_image_unresolved", str(error))
    native_blockers = task_blockers(pinned)
    if native_blockers:
        return source_defect(
            "static_blockers_remain",
            f"{pinned.id}: static blockers remain after base pinning: {sorted(native_blockers)}",
        )
    try:
        outcome = convert_cohort_task(pinned, input_task_sha256=task_spec_sha256(pinned))
    except CohortConversionRejected as error:
        return source_defect("harbor_cohort_rejected", str(error))
    if outcome.task.answer_type not in (AnswerType.WORKSPACE_STATE, AnswerType.TEXT):
        return source_defect(
            "unexpected_answer_type",
            f"{pinned.id}: the cohort conversion produced answer type {outcome.task.answer_type}",
        )
    converted_blockers = task_blockers(outcome.task, docker_build=DockerBuildExecution.DECLARATIVE)
    if converted_blockers:
        return source_defect(
            "static_blockers_remain",
            f"{pinned.id}: static blockers remain on the converted task: {sorted(converted_blockers)}",
        )
    repaired = outcome.task.model_copy(update={"id": row.id, "source": row.source})
    changes = tuple(
        NormalizationChange(
            field=name,
            reason="Executable TaskSpec repair at the pinned Atlas input through the maintained repair workflow",
            original=before,
            replacement=after,
        )
        for name, before, after in (
            ("id", outcome.task.id, repaired.id),
            ("source", outcome.task.source.model_dump_json(), repaired.source.model_dump_json()),
        )
        if before != after
    )
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
