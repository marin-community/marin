# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the pinned web-search MCQA cohort into in-process MCQA TaskSpecs.

The excluded declaration pins a retained Harbor cohort whose rows are native
packages with a ``NoGrader`` placeholder. Each package's verifier resources carry
the original Nemotron Gym MCQA contract: an ``instruction.md`` with the
``\\boxed{}``-free option list and a ``tests/verifier_data.json`` holding the
expected option letter and the source's extraction regex. The row converter
rebuilds that unpacked archive shape from the verifier resources and applies the
maintained knowledge-MCQA conversion, so the letter grading runs in process and
the answer-file delivery wrapper becomes the option-letter convention — the same
rewriting the sibling ``knowledge-mcqa-v2`` catalog conversion applies.

A row whose package bytes the conversion cannot express (missing instruction or
verifier data, an unknown extraction regex, a key outside the listed options) is
a typed rejection with its evidence, never a silent rewrite.
"""

import base64
import json

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    INSTRUCTION,
    VERIFIER_DATA,
)
from experiments.post_training.task_curation.datasets.tasktrove.qa import convert_knowledge_mcqa
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

CONFIG = "laion__nemotron-gym-knowledge-web-search-mcqa-v2"


def retained_package(row: RawRow) -> dict | ImportRejection:
    """One retained carrier row's unpacked archive shape, rebuilt from its package bytes."""
    try:
        task = TaskSpec.model_validate_json(row.data["task_spec"])
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("missing_task_spec", f"The row carries no parsable TaskSpec: {error}")
    files: dict[str, str] = {}
    file_metadata: dict[str, dict] = {}
    for resource in task.resources.verifier:
        content = getattr(resource.source, "content_base64", None)
        if not isinstance(content, str):
            return unsupported("non_inline_package", f"{resource.path}: the package file is not an inline resource")
        files[resource.path] = content
        file_metadata[resource.path] = {"mode": resource.mode, "mtime_ns": resource.mtime_ns}
    if INSTRUCTION not in files:
        return unsupported("missing_instruction", f"The package carries no {INSTRUCTION}")
    data = {
        "path": task.source.row or row.data.get("path", ""),
        "instruction": base64.b64decode(files[INSTRUCTION]).decode(),
        "files": files,
        "file_metadata": file_metadata,
        "archive_links": {},
        "directory_metadata": {},
    }
    if VERIFIER_DATA in files:
        try:
            data["verifier_data"] = json.loads(base64.b64decode(files[VERIFIER_DATA]))
        except (UnicodeDecodeError, ValueError) as error:
            return source_defect("invalid_verifier_data", str(error))
    return data


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    """Convert one retained MCQA row through the maintained knowledge-MCQA conversion."""
    data = retained_package(row)
    if isinstance(data, ImportRejection):
        return data
    converted = TaskTroveConverter(CONFIG, convert_knowledge_mcqa)(
        RawRow(id=row.id, source=row.source, data=data), context
    )
    return converted


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=reference_reply),
)
