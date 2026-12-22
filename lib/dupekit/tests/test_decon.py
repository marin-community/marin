# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pytest
from dupekit import DeconKeyTable, decon_text_stream, decon_window_hashes


def test_decon_text_stream_normalizes_latex_nfkc_and_punctuation():
    assert decon_text_stream("**What is $\\frac{1}{3}$ of 12?**") == "whatis13of12"
    assert decon_text_stream("\uff31\uff11: \uff21") == "q1a"
    assert decon_text_stream("\u0391\u03a3") == "\u03b1\u03c2"
    assert decon_text_stream("\u0b47\u0b3e\u05b0") == ""


def test_decon_window_hashes_and_key_table_scan_readings():
    question = "Which planet of the solar system has the most moons in total?"
    stream = decon_text_stream(question)
    hashes = decon_window_hashes(stream, 20)
    assert len(hashes) == len(stream) - 19
    key_hash = hashes[10].as_py()

    table = DeconKeyTable(pa.array([key_hash], type=pa.uint64()))
    assert table.found(hashes) == [0]
    assert table.scan_record(f"intro {question} outro", 20) == [0]

    once = json.dumps({"text": question.replace(" ", "\n")})
    twice = json.dumps({"row": once})
    assert table.scan_record(once, 20) == [0]
    assert table.scan_record(twice, 20) == [0]
    assert table.scan_piece(once, 20) == []
    assert table.scan_record("unrelated weather forecast text", 20) == []


def test_decon_key_table_validates_inputs():
    with pytest.raises(ValueError, match="strictly sorted"):
        DeconKeyTable(pa.array([2, 1], type=pa.uint64()))
    with pytest.raises(ValueError, match="strictly sorted"):
        DeconKeyTable(pa.array([5, 5], type=pa.uint64()))
    with pytest.raises(ValueError, match="width must be positive"):
        decon_window_hashes("abcdefghijklmnopqrst", 0)
