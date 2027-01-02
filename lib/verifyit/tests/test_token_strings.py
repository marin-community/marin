# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.json_comparison import json_values_equal
from verifyit.token_strings import string_tokens, tokens_equal


@pytest.mark.parametrize(
    "expected,actual,equal",
    [
        ("M 33 59 l 274 29 Z", "M33,59 l274,29 Z", True),
        ("M 33 59 l 274 29 Z", "m 33 59 l 274 29 z", False),
        ("M 33 59 L 274 29", "M 33 59 l 274 29", False),
        ("M 33 59", "M 33 59.0", True),
        ("M 33 59", "M 33 60", False),
        ("M 1e2 2", "M 100 2", True),
        ("translate(-9 -32)", "translate(-9,-32)", False),
        ("Lot 7", "Lot7", True),
        ("M 33 59 Z", "M 33 59 Z L 1 1", False),
        ("#ffcc00", "#FFCC00", False),
        # Commands may abut, because SVG writes ``zM`` for the same command sequence as ``z M``.
        # A comma separates coordinates only: a run, a comma after a command, or a trailing comma
        # is not another spelling of the same path.
        ("M 33 59 Z", "M,,,33,,59,,,Z", False),
        ("M 33 59", "M,33 59", False),
        ("M 33 59", "M 33 59,", False),
        ("M 33 59", "M 33 59 Z,", False),
    ],
)
def test_tokens_compare_a_value_regardless_of_its_separators(expected, actual, equal):
    assert tokens_equal(expected, actual) is equal


@pytest.mark.parametrize(
    "expected,actual,equal",
    [
        ("M 0 0 z M 1 1", "M0 0zM1 1", True),
        ("M33,59 l274,29 Z", "M 33 59 l 274 29 Z", True),
        ("M 33 59 Z", "M,,,33,,59,,,Z", False),
    ],
)
def test_path_data_compares_its_commands_one_letter_at_a_time(expected, actual, equal):
    assert tokens_equal(expected, actual, single_letters=True) is equal


def test_text_keeps_letter_runs_so_a_split_word_is_not_the_same_spelling():
    assert tokens_equal("home", "h ome") is False
    assert tokens_equal("home 3", "home3") is True


@pytest.mark.parametrize("value", ["", "   ", "#ffcc00", "M 1e999 2", "fill:#333"])
def test_tokens_reject_text_that_is_not_a_sequence_of_letter_runs_and_numbers(value):
    assert string_tokens(value) is None


@pytest.mark.parametrize(
    "expected,actual,equal",
    [
        ({"items": [{"d": "M 33 59 L 274 29 Z"}]}, {"items": [{"d": "M33,59 L274,29 Z"}]}, True),
        ({"d": "M 33 59"}, {"d": "M 33 59 Z"}, False),
        ({"transform": "translate(-9 -32)"}, {"transform": "translate(-9,-32)"}, False),
        ({"D": "M 33 59"}, {"D": "M33,59"}, False),
        ([{"d": "M 1 2"}], [{"d": "M1,2"}], True),
        ({"text": "Lot 7"}, {"text": "Lot7"}, False),
        # Only the path attribute splits commands; a text member keeps letter runs.
        ({"d": "M0 0zM1 1"}, {"d": "M 0 0 z M 1 1"}, True),
        ({"text": "home"}, {"text": "h ome"}, False),
    ],
)
def test_json_comparison_applies_token_spelling_only_to_the_named_members(expected, actual, equal):
    assert json_values_equal(expected, actual, token_spelling_keys=("d",)) is equal
    assert json_values_equal(expected, actual) is (expected == actual)
