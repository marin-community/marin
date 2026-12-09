# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.candidate import grade_candidate
from verifyit.grade import Status
from verifyit.spec import ArcGridSpec

EXPECTED = ((1, 2), (3, 4))


@pytest.mark.parametrize(
    "response,reward",
    [
        ("The answer is \\boxed{[[1, 2], [3, 4]]}", 1),
        ("```json\n[[1, 2], [3, 4]]\n```", 1),
        # The first boxed grid wins over a later bare grid, as in the reference parser.
        ("\\boxed{[[1, 2], [3, 4]]} then [[0, 0], [0, 0]]", 1),
        # Without a box, the last bracketed value is the answer.
        ("first [[1, 2], [3, 4]] then [[0, 0], [0, 0]]", 0),
        ("[[1, 2], [3, 5]]", 0),
        ("[[1, 2]]", 0),
        ("[[1.0, 2], [3, 4]]", 0),
        ('[[1, 2], [3, 4]] {"note": 1}', 0),
        ("[[1, 2], [3, 4]", 0),
        # Non-finite cells are invalid grids; a boxed one is still the answer, as in the reference parser.
        ("[[NaN, 2], [3, 4]]", 0),
        ("\\boxed{[[1e309, 2], [3, 4]]}", 0),
        ("\\boxed{[[NaN, 2], [3, 4]]} later [[1, 2], [3, 4]]", 0),
        ("no grid here", 0),
    ],
)
def test_arc_grid_extracts_like_reference_and_requires_exact_grid(response, reward):
    result = grade_candidate(ArcGridSpec(expected=EXPECTED, weight=0.5), response, {})
    assert result.status == Status.SCORED
    assert result.reward == reward
    assert result.detail["metric_weights"] == {"accuracy": 0.5}
