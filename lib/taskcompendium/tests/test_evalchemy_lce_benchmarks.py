# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import csv
import io
import unicodedata
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics, PackageSpec
from verifyit.grade import InvalidTask

from taskcompendium.convert.answers import source_evidence
from taskcompendium.importers.aa_lcr import (
    ARCHIVE_FILENAME,
    DOCUMENTS_INPUT,
    convert_aa_lcr,
    documents_by_set,
    read_aa_lcr,
    render_aa_lcr_prompt,
)
from taskcompendium.importers.evalchemy.scorers.long_context import grade_ruler
from taskcompendium.importers.ruler import config_of, convert_ruler, read_ruler, ruler_prompt
from taskcompendium.models import EnvironmentRequirements, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

LLAMA_USER = (
    "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n"
    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
)
LLAMA_ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def ruler_row(prompt: str, *, answers=("8090293",), index: int = 0) -> dict:
    return {
        "index": index,
        "input": LLAMA_USER + prompt + LLAMA_ASSISTANT,
        "answers": list(answers),
        "length": len(prompt),
    }


def write_parquet(path: Path, rows: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_rendered_chat_wrapper_is_stripped_back_to_the_ruler_prompt():
    prompt = "A special magic number is hidden within the text.\nThe sky is blue.\nWhat is it? It is"

    assert ruler_prompt(LLAMA_USER + prompt + LLAMA_ASSISTANT) == prompt


def test_a_rendered_row_without_the_user_turn_is_rejected():
    with pytest.raises(ValueError, match="llama-3 user-turn wrapper"):
        ruler_prompt("A special magic number is hidden within the text.")


def test_a_rendered_row_with_a_second_turn_keeps_its_text_as_paragraphs():
    second = "\n\nBelow is the list again.\n" + LLAMA_ASSISTANT + " Answer: the top ten are"
    prompt = ruler_prompt(LLAMA_USER + "first round" + LLAMA_ASSISTANT + "a worked answer" + second + LLAMA_ASSISTANT)

    assert prompt == ("first round\n\na worked answer\n\nBelow is the list again.\n\n Answer: the top ten are")
    assert "<|" not in prompt


def test_config_directory_names_carry_task_and_target_length():
    assert config_of(StoragePath("s3://bucket/niah_single_1_32k/validation-00000-of-00001.parquet")) == (
        "niah_single_1",
        32768,
    )
    assert config_of(StoragePath("s3://bucket/qa_2_1M/validation-00000-of-00001.parquet")) == ("qa_2", 1048576)


def test_an_unknown_config_directory_is_rejected():
    with pytest.raises(ValueError, match="Unexpected RULER config directory"):
        config_of(StoragePath("s3://bucket/made_up_32k/part-0.parquet"))


def test_reader_tags_each_row_with_its_task_and_length(tmp_path):
    path = tmp_path / "vt_64k" / "validation-00000-of-00001.parquet"
    path.parent.mkdir()
    write_parquet(path, [ruler_row("A variable is set to 1234.", answers=("1234", "5678"), index=7)])

    rows = list(read_ruler(StoragePath(str(path)), ConversionContext(inputs={}, grader_environment=None)))

    assert rows == [
        {
            "source_index": 7,
            "task": "vt",
            "length": 65536,
            "input": LLAMA_USER + "A variable is set to 1234." + LLAMA_ASSISTANT,
            "answers": ("1234", "5678"),
            "measured_tokens": len("A variable is set to 1234."),
        }
    ]


def test_a_row_without_references_is_rejected(tmp_path):
    path = tmp_path / "vt_64k" / "validation-00000-of-00001.parquet"
    path.parent.mkdir()
    write_parquet(path, [ruler_row("A variable is set to 1234.", answers=())])

    with pytest.raises(ValueError, match="no reference answer"):
        list(read_ruler(StoragePath(str(path)), ConversionContext(inputs={}, grader_environment=None)))


@pytest.mark.parametrize(
    ("metric", "expected", "response", "score"),
    [
        ("string_match_all", ("1234", "5678"), "the values are 1234 and 5678", 1.0),
        ("string_match_all", ("1234", "5678"), "only 1234", 0.5),
        ("string_match_all", ("1234",), "nothing relevant", 0.0),
        ("string_match_part", ("1234", "5678"), "only 5678", 1.0),
        ("string_match_part", ("1234", "5678"), "nothing relevant", 0.0),
    ],
)
def test_ruler_metrics_score_substring_recall_over_the_whole_reply(metric, expected, response, score):
    reward = grade_ruler(metric, expected, response)

    assert reward.reward == score


def test_ruler_metric_matching_is_case_insensitive():
    assert grade_ruler("string_match_all", ("Worried-Colt",), "the worrying colt").reward == 0.0
    assert grade_ruler("string_match_all", ("Worried-Colt",), "WORRIED-COLt").reward == 1.0


@pytest.mark.parametrize(
    ("metric", "expected", "message"),
    [("string_match_all", (), "at least one reference"), ("find_common_words", ("a",), "Unknown RULER metric")],
)
def test_grading_rejects_a_task_it_cannot_score(metric, expected, message):
    with pytest.raises(InvalidTask, match=message):
        grade_ruler(metric, expected, "anything")


def aa_lcr_archive(path: Path, documents: dict[str, dict[str, str]]) -> None:
    """Write the publisher's archive layout, storing member names as cp437-mangled UTF-8."""
    with zipfile.ZipFile(path, "w") as archive:
        for set_id, files in documents.items():
            for name, text in files.items():
                member = f"lcr/Legal/{set_id}/{name}"
                archive.writestr(member.encode("utf-8").decode("cp437"), text)


def aa_lcr_context(tmp_path: Path, documents: dict[str, dict[str, str]]) -> ConversionContext:
    context = tmp_path / "documents"
    context.mkdir()
    aa_lcr_archive(context / ARCHIVE_FILENAME, documents)
    return ConversionContext(inputs={DOCUMENTS_INPUT: StoragePath(str(context))}, grader_environment=None)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aa_lcr_row(**overrides) -> dict:
    row = {
        "Unnamed: 0": "0",
        "document_category": "Legal",
        "document_set_id": "legal_eu_ai",
        "question_id": "1",
        "question": "Which article sets the fine cap?",
        "answer": "Article 99",
        "data_source_filenames": "The-AI-Act.txt;notes.txt",
        "data_source_urls": "https://example.invalid/a;https://example.invalid/b",
        "input_tokens": "94494",
    }
    row.update(overrides)
    return row


def test_archive_member_names_are_transcoded_and_grouped_by_set(tmp_path):
    documents = {"legal_eu_ai": {"The-AI-Act \u2013 final.txt": "text"}}
    context = aa_lcr_context(tmp_path, documents)

    groups = documents_by_set(StoragePath(str(context.inputs[DOCUMENTS_INPUT])) / ARCHIVE_FILENAME)

    assert groups == {"legal_eu_ai": {"The-AI-Act \u2013 final.txt": "text"}}


def test_document_matching_normalizes_precomposed_and_decomposed_names(tmp_path):
    """The archive stores ``s`` plus a combining cedilla; the CSV stores the precomposed ``ş``."""
    stored = "402813954 Bas\u0327ev.txt"
    published = "402813954 Ba\u015fev.txt"
    assert stored != published
    assert unicodedata.normalize("NFC", stored) == unicodedata.normalize("NFC", published)
    context = aa_lcr_context(tmp_path, {"legal_eu_ai": {stored: "text"}})
    csv_path = tmp_path / "AA-LCR_Dataset.csv"
    write_csv(csv_path, [aa_lcr_row(data_source_filenames=published)])

    rows = list(read_aa_lcr(StoragePath(str(csv_path)), context))

    assert rows[0]["documents"] == [(published, "text")]


def test_reader_pairs_each_question_with_its_declared_documents(tmp_path):
    documents = {"legal_eu_ai": {"The-AI-Act.txt": "Article 99 caps fines.", "notes.txt": "Notes."}}
    context = aa_lcr_context(tmp_path, documents)
    csv_path = tmp_path / "AA-LCR_Dataset.csv"
    write_csv(csv_path, [aa_lcr_row()])

    rows = list(read_aa_lcr(StoragePath(str(csv_path)), context))

    assert len(rows) == 1
    assert rows[0]["documents"] == [("The-AI-Act.txt", "Article 99 caps fines."), ("notes.txt", "Notes.")]
    assert rows[0]["question_id"] == 1
    assert rows[0]["category"] == "Legal"


@pytest.mark.parametrize(
    ("documents", "row", "message"),
    [
        ({"legal_eu_ai": {"The-AI-Act.txt": "Article 99 caps fines."}}, {}, "absent from legal_eu_ai"),
        ({"other_set": {"The-AI-Act.txt": "text"}}, {}, "unknown document set"),
        (
            {"legal_eu_ai": {"The-AI-Act.txt": "a", "notes.txt": "b"}},
            {"input_tokens": "1048576"},
            "reserved context window",
        ),
    ],
)
def test_reader_rejects_a_row_the_pinned_archive_cannot_serve(tmp_path, documents, row, message):
    context = aa_lcr_context(tmp_path, documents)
    csv_path = tmp_path / "AA-LCR_Dataset.csv"
    write_csv(csv_path, [aa_lcr_row(**row)])

    with pytest.raises(ValueError, match=message):
        list(read_aa_lcr(StoragePath(str(csv_path)), context))


def test_rendered_prompt_lists_documents_then_the_question():
    prompt = render_aa_lcr_prompt([("a.txt", "  first  "), ("b.txt", "second")], "What is it?")

    assert prompt == (
        '<document name="a.txt">\nfirst\n</document>\n\n'
        '<document name="b.txt">\nsecond\n</document>\n\n'
        "<question>\nWhat is it?\n</question>\n\n"
        "Answer the question using only the documents above. Show your reasoning, then end with a final "
        "line that begins 'Final answer:' followed by the answer."
    )


def test_conversion_keeps_document_texts_out_of_task_evidence(tmp_path):
    context = aa_lcr_context(tmp_path, {"legal_eu_ai": {"The-AI-Act.txt": "Article 99 caps fines.", "notes.txt": "N"}})
    row = RawRow(
        "aa-lcr-0",
        Source(dataset="AA-LCR", revision="0" * 40, row="0", importer_revision="1"),
        {
            "question_id": 1,
            "document_set_id": "legal_eu_ai",
            "category": "Legal",
            "question": "Which article sets the fine cap?",
            "answer": "Article 99",
            "input_tokens": 94494,
            "document_names": ["The-AI-Act.txt", "notes.txt"],
            "documents": [("The-AI-Act.txt", "Article 99 caps fines."), ("notes.txt", "N")],
        },
    )

    task = convert_aa_lcr(row, context)
    evidence = source_evidence(task)

    assert evidence["document_names"] == ["The-AI-Act.txt", "notes.txt"]
    assert "Article 99 caps fines." not in str(evidence)
    assert "Article 99 caps fines." in task.context.events[0].content


def test_conversion_of_a_row_without_documents_is_rejected():
    row = RawRow(
        "aa-lcr-0",
        Source(dataset="AA-LCR", revision="0" * 40, row="0", importer_revision="1"),
        {
            "question_id": 1,
            "document_set_id": "legal_eu_ai",
            "category": "Legal",
            "question": "Which article sets the fine cap?",
            "answer": "Article 99",
            "input_tokens": 94494,
            "document_names": [],
            "documents": [],
        },
    )
    with pytest.raises(ValueError, match="no documents"):
        convert_aa_lcr(row, ConversionContext(inputs={}, grader_environment=None))


def test_ruler_conversion_keeps_the_haystack_out_of_task_evidence():
    row = RawRow(
        "vt-0",
        Source(dataset="RULER", revision="0" * 40, row="0", importer_revision="1"),
        {
            "source_index": 0,
            "task": "vt",
            "length": 65536,
            "input": LLAMA_USER + "A variable is set to 1234. Answer:" + LLAMA_ASSISTANT,
            "answers": ("1234",),
            "measured_tokens": 65536,
        },
    )

    task = convert_ruler(
        row,
        ConversionContext(
            inputs={},
            grader_environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                package_spec=PackageSpec(pypi_packages=("verifyit",)),
            ),
        ),
    )

    assert task.context.events[0].content == "A variable is set to 1234. Answer:"
    assert task.labels["ruler.task"] == "vt"
    # The haystack is the prompt, not a task resource: only the reference answers are evidence.
    evidence = str(source_evidence(task))
    assert "A variable is set to 1234." not in evidence
    assert LLAMA_USER not in evidence


def test_zip_without_documents_is_rejected(tmp_path):
    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("README.md", "nothing")

    with pytest.raises(ValueError, match="no lcr/"):
        documents_by_set(StoragePath(str(path)))


def test_zip_member_reading_keeps_a_name_that_is_not_mangled_utf8(tmp_path):
    """``café.txt`` is stored as cp437 bytes, so transcoding back to UTF-8 fails and the name stands."""
    path = tmp_path / "docs.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("lcr/Legal/set_a/caf\u00e9.txt", "text")

    assert documents_by_set(StoragePath(str(path))) == {"set_a": {"caf\u00e9.txt": "text"}}


def test_csv_reader_uses_utf8_text(tmp_path):
    """The publisher's CSV holds UTF-8 names; the reader keeps them intact for archive matching."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(aa_lcr_row()))
    writer.writeheader()
    writer.writerow(aa_lcr_row(data_source_filenames="No cheat-codes needed \u2013 guide.txt"))
    csv_path = tmp_path / "AA-LCR_Dataset.csv"
    csv_path.write_text(buffer.getvalue(), encoding="utf-8")
    context = aa_lcr_context(tmp_path, {"legal_eu_ai": {"No cheat-codes needed \u2013 guide.txt": "text"}})

    rows = list(read_aa_lcr(StoragePath(str(csv_path)), context))

    assert rows[0]["document_names"] == ["No cheat-codes needed \u2013 guide.txt"]
