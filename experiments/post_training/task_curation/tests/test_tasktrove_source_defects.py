# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A reviewed TaskTrove defect drops its exact row path and leaves its neighbours converting."""

import pytest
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


@pytest.mark.parametrize(
    "path, reason",
    [
        ("multifile-0776", "reviewed_defect"),
        ("multifile-0775", None),
        ("multifile-776", None),
        ("multifile-07760", None),
        ("multifile-2521", "reviewed_defect"),
        ("multifile-2520", None),
        ("multifile-2522", None),
        ("multifile-0798", "reviewed_defect"),
        ("multifile-0797", None),
        ("multifile-0799", None),
    ],
)
def test_only_the_recorded_row_path_is_dropped(path, reason):
    """The neighbour, the unpadded spelling and the longer id all still convert."""
    converted = convert_row(MULTIFILE, tasktrove_row(MULTIFILE_FILES, path=path))
    if reason is None:
        assert not isinstance(converted, ImportRejection)
        return
    assert isinstance(converted, ImportRejection)
    assert converted.kind is ImportFailureKind.SOURCE_DEFECT
    assert converted.reason == reason
