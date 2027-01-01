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
    passed, detail = HEADING_DEPTH("## Overview", params)
    assert passed is False
    assert detail == "levels must be a non-empty list of integers"


def test_heading_depth_passes_a_judge_constraint_gate():
    spec = IfevalSpec((Constraint("detectable_format:heading_depth", {"levels": [2]}),))
    assert grade_ifeval_candidate(spec, "## Overview").reward == 1.0
    assert grade_ifeval_candidate(spec, "# Overview").reward == 0.0
