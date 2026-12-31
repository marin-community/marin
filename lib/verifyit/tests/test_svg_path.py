# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.json_comparison import StringPolicy, json_values_equal
from verifyit.svg_path import path_tokens, paths_equal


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
        ("M 33 59 Z", "M 33 59 Z L 1 1", False),
    ],
)
def test_path_tokens_compare_one_drawing_regardless_of_separators(expected, actual, equal):
    assert paths_equal(expected, actual) is equal


@pytest.mark.parametrize("value", ["", "   ", "path M 1", "M 1e999 2"])
def test_path_tokens_reject_text_that_is_not_one_path_sequence(value):
    assert path_tokens(value) is None


@pytest.mark.parametrize(
    "expected,actual,equal",
    [
        ({"items": [{"d": "M 33 59 L 274 29 Z"}]}, {"items": [{"d": "M33,59 L274,29 Z"}]}, True),
        ({"d": "M 33 59"}, {"d": "M 33 59 Z"}, False),
        ({"transform": "translate(-9 -32)"}, {"transform": "translate(-9,-32)"}, False),
        ({"D": "M 33 59"}, {"D": "M33,59"}, False),
        ([{"d": "M 1 2"}], [{"d": "M1,2"}], True),
    ],
)
def test_json_comparison_applies_the_svg_path_policy_to_path_values(expected, actual, equal):
    assert json_values_equal(expected, actual, string_policy=StringPolicy.SVG_PATH) is equal
    assert json_values_equal(expected, actual) is (expected == actual)
