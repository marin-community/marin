# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A reviewed multifile source defect is returned as a typed conversion rejection."""

from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection

from experiments.post_training.task_curation.datasets.tasktrove import python_tests
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.tests.conversion import convert_row, tasktrove_row

MULTIFILE = next(
    source.config
    for source in python_tests.sources()
    if isinstance(source.config, CurationRecipe) and source.config.name == "tasktrove-multifile"
)
"""The multifile recipe the reviewed drop is recorded against."""

MULTIFILE_FILES = {
    "instruction.md": (
        b"# Three-module project\n\n"
        b"- /app/core.py\n"
        b"- /app/processor.py\n"
        b"  - from app.core import extract_data_types_from_content\n"
    ),
    "environment/Dockerfile": b"FROM python:3.11-slim-bookworm\nWORKDIR /app\n",
    "tests/test.sh": b"#!/bin/sh\nexit 1\n",
    "tests/test_multifile.py": b"from core import extract_data_types_from_lines\n\ndef test_core():\n    assert True\n",
}
"""A multifile archive that converts, so only the row's path decides its outcome."""


def test_reviewed_multifile_defect_is_rejected_before_conversion():
    converted = convert_row(MULTIFILE, tasktrove_row(MULTIFILE_FILES, path="multifile-2521"))
    assert isinstance(converted, ImportRejection)
    assert converted.kind is ImportFailureKind.SOURCE_DEFECT
    assert converted.reason == "reviewed_defect"
    assert "Could not locate /app package" in converted.detail
