# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pytest
from dupekit import DeconKeyTable, decon_stream_with_offsets, decon_text_stream, decon_window_hashes


def test_decon_text_stream_normalizes_latex_nfkc_and_punctuation():
    assert decon_text_stream("**What is $\\frac{1}{3}$ of 12?**") == "whatis13of12"
    assert decon_text_stream("\uff31\uff11: \uff21") == "q1a"
    assert decon_text_stream("\u0391\u03a3") == "\u03b1\u03c2"
    assert decon_text_stream("\u0391\u03a3.\u0391") == "\u03b1\u03c3\u03b1"
    assert decon_text_stream("\u0b47\u0b3e\u05b0") == ""


def test_decon_window_hashes_and_key_table_scan_readings():
    question = "Which planet of the solar system has the most moons in total?"
    stream = decon_text_stream(question)
    hashes = decon_window_hashes(stream, 20)
    assert len(hashes) == len(stream) - 19
    key_hash = hashes[10].as_py()

    table = DeconKeyTable(pa.array([key_hash], type=pa.uint64()))
    assert table.found(hashes) == [0]
    # Null slot whose underlying Arrow buffer still holds `key_hash` must not match.
    null_masked = pa.Array.from_buffers(
        pa.uint64(),
        1,
        [pa.py_buffer(bytes([0])), pa.array([key_hash], type=pa.uint64()).buffers()[1]],
        null_count=1,
    )
    assert table.found(null_masked) == []
    assert table.scan_record(f"intro {question} outro", 20) == [0]

    once = json.dumps({"text": question.replace(" ", "\n")})
    twice = json.dumps({"row": once})
    assert table.scan_record(once, 20) == [0]
    assert table.scan_record(twice, 20) == [0]
    assert table.scan_piece(once, 20) == []
    assert table.scan_record("unrelated weather forecast text", 20) == []


def test_decon_key_table_rejects_unsorted_or_duplicate_keys():
    with pytest.raises(ValueError, match="strictly sorted"):
        DeconKeyTable(pa.array([2, 1], type=pa.uint64()))
    with pytest.raises(ValueError, match="strictly sorted"):
        DeconKeyTable(pa.array([5, 5], type=pa.uint64()))


def test_decon_key_table_scan_batch_string_and_large_string():
    question = "Which planet of the solar system has the most moons in total?"
    stream = decon_text_stream(question)
    key_hash = decon_window_hashes(stream, 20)[10].as_py()
    table = DeconKeyTable(pa.array([key_hash], type=pa.uint64()))

    long_doc = "x" * 200
    docs = [
        "unrelated text",
        None,
        f"prefix {question} suffix",
        json.dumps({"q": question.replace(" ", "\n")}),
        long_doc,
    ]
    expected_chars = sum(len(d) for d in docs if d is not None)
    for arr_type in (pa.string(), pa.large_string(), pa.string_view()):
        scan = table.scan_batch(pa.array(docs, type=arr_type), 20, 150)
        assert scan.matched == [(2, [0]), (3, [0])]
        assert scan.long_rows == [4]
        assert scan.total_chars == expected_chars


def test_decon_stream_with_offsets_matches_prefix_search():
    text = (
        "Intro: \\frac{1}{2} e\u0301 \u1100\u1161\u11a8 "
        "\uff3c\uff46\uff52\uff41\uff43e\u0301 \\e\u0301\u0323x \\l\u0304\u0301\u0323x \u0391\u03a3.\u0391 "
        "\ufb01x \u0391\u03a3 \u0130 plain 123!"
    )
    stream, offsets = decon_stream_with_offsets(text)
    assert stream == decon_text_stream(text)
    assert len(offsets) == len(stream)
    for pos, got in enumerate(offsets.to_pylist()):
        low, high = 0, len(text)
        while low < high:
            mid = (low + high) // 2
            if len(decon_text_stream(text[:mid])) > pos:
                high = mid
            else:
                low = mid + 1
        assert got == low, pos
