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


def test_ruler_indexes_every_config_with_reference_answers(monkeypatch):
    config = AAEvalConfig(
        name="RULER",
        subdir="ruler",
        source_revision="0" * 40,
        expected_records=2,
        official_records=2,
        hf_id="self-long/RULER-llama3-1M",
        subset=None,
        split="validation",
        record_type=AARecordType.RULER_TASK,
        text_fields=("input",),
        list_fields=("answers",),
        subsets=("niah_single_1_32k",),
    )
    rows = [
        {"config": "niah_single_1_32k", "source_index": 0, "input": "haystack question", "answers": ["1234"]},
        {"config": "niah_single_1_32k", "source_index": 1, "input": "second haystack", "answers": ["5678"]},
    ]
    monkeypatch.setattr(
        corpus, "load_dataset", lambda hf_id, name, split, revision: rows if name == config.subsets[0] else []
    )

    records = _aa_records(list(_iter_aa_rows(config)), config)

    assert [record["id"] for record in records] == ["ruler-niah_single_1_32k-0", "ruler-niah_single_1_32k-1"]
    assert records[0]["text"] == "haystack question\n\n1234"


def test_ruler_configuration_requires_its_subsets():
    config = AAEvalConfig(
        name="RULER",
        subdir="ruler",
        source_revision="0" * 40,
        expected_records=0,
        official_records=0,
        hf_id="self-long/RULER-llama3-1M",
        subset=None,
        split="validation",
        record_type=AARecordType.RULER_TASK,
        text_fields=("input",),
    )
    with pytest.raises(ValueError, match="subsets are required"):
        list(_iter_aa_rows(config))


def test_the_registered_ruler_entry_covers_every_task_and_curriculum_length():
    (ruler,) = [config for config in corpus.AA_EVALS if config.name == "RULER"]

    assert len(ruler.subsets) == 13 * 4
    assert all(subset.endswith(("_32k", "_64k", "_128k", "_256k")) for subset in ruler.subsets)
    assert ruler.expected_records == 15_600


def test_staging_unknown_aa_benchmarks_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "marin_prefix", lambda: str(tmp_path))

    with pytest.raises(ValueError, match="Unknown AA benchmarks"):
        corpus._stage_aa_benchmarks(("Not A Benchmark",))


def test_staging_refuses_a_sealed_corpus_version(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "marin_prefix", lambda: str(tmp_path))
    manifest = tmp_path / corpus.EVALS_RELATIVE / corpus.AA_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"status": "complete"}')

    with pytest.raises(ValueError, match="already sealed"):
        corpus._stage_aa_benchmarks(("RULER",))
