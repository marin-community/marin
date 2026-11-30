# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the pinned web-search MCQA cohort into in-process MCQA TaskSpecs.

Two retained layouts express the same MCQA contract. The original retained
Harbor cohort's rows are native packages with a ``NoGrader`` placeholder whose
verifier resources carry the original Nemotron Gym MCQA contract: an
``instruction.md`` with the ``\\boxed{}``-free option list and a
``tests/verifier_data.json`` holding the expected option letter and the
source's extraction regex. The re-packaged cohort's rows are self-contained
TaskSpecs: the question rides in the conversation, the mcq grader carries its
expected option in its parameters, and the verifier resources are empty. The
row converter handles both: the package layout rebuilds the unpacked archive
shape and applies the maintained knowledge-MCQA conversion; the self-contained
layout validates the contract and passes the TaskSpec through. Either way the
letter grading runs in process and the answer-file delivery wrapper becomes
the option-letter convention.

A row the conversion cannot express (missing instruction in either layout, an
unknown extraction regex, a key outside the listed options) is a typed
rejection with its evidence, never a silent rewrite.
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


def self_contained_mcqa_task(row: RawRow) -> TaskSpec | None:
    """The re-packaged cohort's self-contained MCQA TaskSpec row, when the row is one.

    The re-packaged cohort's rows are already the final contract: the question
    rides in the conversation, the mcq grader carries its expected option in its
    parameters, and the verifier resources are empty. Returns ``None`` when the
    row is the older package layout instead.
    """
    try:
        task = TaskSpec.model_validate_json(row.data["task_spec"])
    except (KeyError, TypeError, ValueError):
        return None
    if any(resource.path == INSTRUCTION for resource in task.resources.verifier):
        return None  # the older package layout: the archived contract is present
    grader = task.grader
    parameters = getattr(grader, "parameters", None) or {}
    expected = parameters.get("expected")
    if not isinstance(expected, str) or not expected.strip():
        return None
    if not any(
        getattr(event, "role", None) == "user" and str(getattr(event, "content", "")).strip()
        for event in task.context.events or ()
    ):
        return None
    return task


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    """Convert one retained MCQA row through the maintained knowledge-MCQA conversion.

    The self-contained layout passes its complete TaskSpec through unchanged
    (the contract is already the final mcq form); the package layout rebuilds
    the unpacked archive shape and applies the knowledge-MCQA conversion.
    """
    task = self_contained_mcqa_task(row)
    if task is not None:
        # The pipeline supplies the task identity (the pinned cohort's provenance);
        # the self-contained row's own id and source stamp predate that binding.
        return task.model_copy(update={"id": row.id, "source": row.source})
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
