# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.environments import FINEDNA_IF_GRADER
from experiments.post_training.task_curation.datasets.finedna.tasks import graded_task, source_binding

SCORER = grade_script(Path(__file__).with_name("if_content_grade.py"))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    metadata = row.data["verifier_metadata"]
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return source_defect("invalid_reference", "Malformed FineDNA instruction metadata")
    if not isinstance(metadata, dict):
        return source_defect("invalid_reference", "Missing FineDNA instruction metadata")
    ids, arguments = metadata.get("instruction_id_list"), metadata.get("kwargs")
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(i, str) and i for i in ids)
        or not isinstance(arguments, list)
        or len(ids) != len(arguments)
        or not all(argument is None or isinstance(argument, dict) for argument in arguments)
    ):
        return source_defect("invalid_reference", "FineDNA requires one argument mapping per instruction")
    return graded_task(row, context, SCORER, {"instruction_id_list": ids, "kwargs": arguments})


# The release provides constraints but no known-correct completion.
INGEST_CONVERTER = source_binding("if", convert, grader=FINEDNA_IF_GRADER)
