# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the AA decontamination-corpus extraction policies."""

import io
import zipfile

import pytest

from experiments.datakit.decontam import prepare_eval_corpus as corpus
from experiments.datakit.decontam.prepare_eval_corpus import (
    AAEvalConfig,
    AARecordType,
    _aa_records,
    _iter_aa_rows,
)


def _archive(entries: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in entries.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_text_archive_indexes_every_document(monkeypatch):
    payload = _archive(
        {
            "lcr/Survey_Reports/sur_con/construction-2030.txt": "construction outlook",
            "lcr/Legal/legal-agreement.txt": "legal text",
            "lcr/notes.md": "part of the prompt set",
        }
    )
    config = AAEvalConfig(
        name="archive",
        subdir="aa_lcr_documents",
        source_revision="0" * 40,
        expected_records=3,
        official_records=3,
        hf_id=None,
        subset=None,
        split="test",
        source_url="https://example.invalid/extracted_text.zip",
        record_type=AARecordType.TEXT_ARCHIVE,
        text_fields=("text",),
    )
    monkeypatch.setattr(corpus, "_download", lambda _url: payload)
    rows = list(_iter_aa_rows(config))
    assert [row["document"] for row in rows] == [
        "lcr/Legal/legal-agreement.txt",
        "lcr/Survey_Reports/sur_con/construction-2030.txt",
        "lcr/notes.md",
    ]
    records = _aa_records(rows, config)
    assert [record["id"] for record in records] == [
        "aa_lcr_documents-lcr/Legal/legal-agreement",
        "aa_lcr_documents-lcr/Survey_Reports/sur_con/construction-2030",
        "aa_lcr_documents-lcr/notes",
    ]
    assert records[0]["text"] == "legal text"


def test_text_archive_record_count_must_match_the_pin(monkeypatch):
    config = AAEvalConfig(
        name="archive",
        subdir="aa_lcr_documents",
        source_revision="0" * 40,
        expected_records=3,
        official_records=3,
        hf_id=None,
        subset=None,
        split="test",
        source_url="https://example.invalid/extracted_text.zip",
        record_type=AARecordType.TEXT_ARCHIVE,
        text_fields=("text",),
    )
    monkeypatch.setattr(corpus, "_download", lambda _url: _archive({"lcr/one.txt": "only one"}))
    with pytest.raises(ValueError, match="expected 3 records, extracted 1"):
        _aa_records(list(_iter_aa_rows(config)), config)
