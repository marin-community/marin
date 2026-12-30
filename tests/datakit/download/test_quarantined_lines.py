# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import msgspec
import pytest
from finestore.sft import SftEvidenceReference
from marin.datakit.download import quarantined_lines
from marin.datakit.download.quarantined_lines import load_jsonl_rows, quarantined_jsonl_lines
from marin.datakit.sft_registration import count_download_rows
from rigging.filesystem.storage_path import StoragePath

AGENTIC_V2 = ("nvidia/Nemotron-SFT-Agentic-v2", "49e79a3be5ab8cf7511a12958b95cfd6408cd8db")


def pin(path):
    return SftEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_load_jsonl_rows_only_ignores_the_lines_it_is_given(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1}\n{bad json}\n{"id": 2}\n')

    assert list(load_jsonl_rows(str(path), frozenset({2}))) == [{"id": 1}, {"id": 2}]
    with pytest.raises(msgspec.DecodeError):
        list(load_jsonl_rows(str(path), frozenset()))


def test_the_quarantine_is_pinned_to_one_revision_of_one_file():
    """A line number is only meaningful for the bytes it was found in."""
    assert quarantined_jsonl_lines(*AGENTIC_V2, "data/tool_calling.jsonl") == frozenset({1095})
    assert quarantined_jsonl_lines(AGENTIC_V2[0], "0" * 40, "data/tool_calling.jsonl") == frozenset()
    assert quarantined_jsonl_lines(*AGENTIC_V2, "data/search.jsonl") == frozenset()


def test_count_download_rows_skips_the_lines_the_conversion_skips(tmp_path, monkeypatch):
    """The row count that pins a population skips exactly the lines its conversion skips."""
    download = tmp_path / "download"
    download.mkdir()
    (download / "rows.jsonl").write_text('{"id": 1}\n{bad json}\n{"id": 2}\n')
    monkeypatch.setattr(quarantined_lines, "QUARANTINED_JSONL_LINES", {(*AGENTIC_V2, "rows.jsonl"): frozenset({2})})

    counted = count_download_rows(
        StoragePath(str(download)),
        (pin(download / "rows.jsonl"),),
        repository=AGENTIC_V2[0],
        revision=AGENTIC_V2[1],
    )

    assert counted == 2
