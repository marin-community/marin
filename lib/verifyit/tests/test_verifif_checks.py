# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.modes.grade_ifeval import grade_ifeval_candidate
from verifyit.modes.ifeval import CONSTRAINTS
from verifyit.spec import Constraint, IfevalSpec

HEADING_DEPTH = CONSTRAINTS["detectable_format:heading_depth"]


@pytest.mark.parametrize(
    "text, levels, passed",
    [
        ("## Document Title\n## Executive Summary", [2], True),
        ("## A heading line much longer than the requested level", [2], True),
        ("### Problem Analysis\n### Bottleneck Detection", [3], True),
        ("## Overview\n### Details\n## Closing", [2, 3], True),
        ("# Title\n## Section\n### Subsection", [1, 2, 3], True),
        ("## Overview\n#### Details", [2, 3], False),
        ("## Overview", [2, 3], False),
        ("## Overview", [3], False),
        ("# Title\n## Section", [2, 3], False),
        ("No headings at all.", [2], False),
        ("", [2], False),
        ("## Overview", [0], False),
        ("## Overview", [], False),
    ],
)
def test_heading_depth_requires_each_requested_markdown_heading_level(text, levels, passed):
    assert HEADING_DEPTH(text, {"levels": levels})[0] is passed


@pytest.mark.parametrize("params", [{}, {"levels": None}, {"levels": "2"}, {"levels": [True]}])
def test_heading_depth_rejects_malformed_levels(params):
    assert HEADING_DEPTH("## Overview", params)[0] is False


def test_heading_depth_passes_a_judge_constraint_gate():
    spec = IfevalSpec((Constraint("detectable_format:heading_depth", {"levels": [2]}),))
    assert grade_ifeval_candidate(spec, "## Overview").reward == 1.0
    assert grade_ifeval_candidate(spec, "# Overview").reward == 0.0


@pytest.mark.parametrize(
    "relation, expected, text, passed",
    [
        ("at least", 2, "- first\n- second\n- third", True),
        ("at least", 2, "- first", False),
        ("less than", 1, "No bullet points here.", True),
        ("less than", 1, "* * *", True),
        ("less than", 1, "- one bullet", False),
        ("at most", 2, "* one\n* two", True),
        ("at most", 2, "* one\n* two\n* three", False),
        ("equal", 2, "* one\n* two", True),
        ("equal", 2, "* one\n* two\n* three", False),
        ("exactly", 2, "* one\n* two", True),
        ("around", 1, "* one\n* two", False),
    ],
)
def test_number_bullet_lists_applies_the_relation(relation, expected, text, passed):
    check = CONSTRAINTS["detectable_format:number_bullet_lists"]
    assert check(text, {"relation": relation, "num_bullets": expected})[0] is passed


def test_number_bullet_lists_defaults_to_exact_count():
    check = CONSTRAINTS["detectable_format:number_bullet_lists"]
    assert check("* one\n* two", {"num_bullets": 2})[0] is True
    assert check("* one\n* two\n* three", {"num_bullets": 2})[0] is False
