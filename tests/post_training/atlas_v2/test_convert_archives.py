# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for Stage 3 reading the package archives a Harbor repository source declares."""

from experiments.post_training.atlas_v2.models import SourceFormat
from experiments.post_training.atlas_v2.stages.convert import _discover_matching_files, _parse_raw_records

_RELPATH = "tasks/0vercl0k--kdmp-parser.fdbb9ef.tar.gz"
_MANIFEST = {
    "files": [
        {"relpath": _RELPATH, "s3_uri": "s3://bucket/raw/tasks/0vercl0k--kdmp-parser.fdbb9ef.tar.gz"},
        {"relpath": "README.md", "s3_uri": "s3://bucket/raw/README.md"},
    ]
}


def test_harbor_package_archive_is_discovered_and_read_as_one_package_row() -> None:
    archive = b"\x1f\x8b\x08\x00package-bytes"

    discovered = _discover_matching_files(_MANIFEST, SourceFormat.HARBOR)

    assert [entry["relpath"] for entry in discovered] == [_RELPATH]
    assert _parse_raw_records(archive, _RELPATH, SourceFormat.HARBOR) == [
        {"name": "0vercl0k--kdmp-parser.fdbb9ef", "archive": archive}
    ]


def test_harbor_task_json_still_reads_as_one_row() -> None:
    payload = b'{"id": "task-1", "prompt": "Solve it."}'

    assert _parse_raw_records(payload, "tasks/task-1/task.json", SourceFormat.HARBOR) == [
        {"id": "task-1", "prompt": "Solve it."}
    ]
