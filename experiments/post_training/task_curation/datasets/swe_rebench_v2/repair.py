# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``atlas-repair`` converter for the repaired SWE-rebench V2.1 population.

The declared ``@repaired-20261119`` pin stages the author's V2.1 parquet rows;
this module converts each row through the maintained repaired-cohort converter
(``convert_row``: condensed shared base images, declared task-start setup, the
upstream Harbor verifier behind the SWE_REBENCH shared-source contract) and
then through the shared native-package repair chain
(``repair_native_package_row``), which re-expresses the package's verifier as
the executable script grader the rollout serves. The package's Dockerfile
``FROM`` bases are already digest-pinned shared images, so the base-pinning
pass is a no-op guard that still refuses any mutable base.

The base-image bindings come from the landed converter module's checked-in
``inputs/`` directory, byte-identical (SHA-256-verified) to the pinned HF
staged document; a staged ``base_images`` input never overrides them, so the
conversion consumes exactly the reviewed, hash-attested bindings. A row the
repaired converter rejects keeps its typed ``source_defect`` rejection
verbatim; a row the cohort conversion cannot express faithfully is rejected
typed rather than silently rewritten.
"""

from pathlib import Path

from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.datasets.harbor_cohort.repair import repair_native_package_row
from experiments.post_training.task_curation.datasets.swe_rebench_v2.convert import (
    IMAGE_BINDINGS_INPUT,
    convert_row,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

HERE = Path(__file__).parent
BINDINGS_INPUT_ROOT = HERE / "inputs"
"""The checked-in staged-input root: byte-identical to the pinned HF bindings document."""


def _repair_context(context: ConversionContext) -> ConversionContext:
    inputs = {name: value for name, value in context.inputs.items() if name != IMAGE_BINDINGS_INPUT}
    return ConversionContext(
        inputs={**inputs, IMAGE_BINDINGS_INPUT: str(BINDINGS_INPUT_ROOT)},
        grader_environment=context.grader_environment,
    )


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert one V2.1 row into an executable TaskSpec, or reject it typed."""
    package = convert_row(row, _repair_context(context))
    if isinstance(package, ImportRejection):
        return package
    return repair_native_package_row(
        row,
        package,
        change_reason="Executable TaskSpec repair of the declared V2.1 pin through the maintained repair workflow",
    )


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
)
