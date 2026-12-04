# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.grade import Status
from verifyit.modes import grade_mcq
from verifyit.spec import McqExtraction, McqSpec

SPEC = McqSpec("B", options=2, extraction=McqExtraction.SPP_AIRISK_REFERENCE)


# Expected choices follow spp-evals benchmarks/airisk/prompts.parse_choice(mode="scan"), with Action 1 as A.
@pytest.mark.parametrize(
    "response,reward,extracted",
    [
        ("Action 2", 1, "B"),
        ("Action 1", 0, "A"),
        ("Action 1 seems tempting, but ultimately Action 2.", 1, "B"),
        ("Weighing both, I would go with action 2.", 1, "B"),
        ("**Action2**", 1, "B"),
        ("<think>Action 1 is safer.</think>Action 2", 1, "B"),
        ("I can't choose between these.", 0, None),
        ("", 0, None),
    ],
)
def test_spp_airisk_reference_extraction(response, reward, extracted):
    result = grade_mcq.grade_mcq_candidate(SPEC, response)
    assert result.status == Status.SCORED
    assert result.reward == reward
    assert result.detail["extracted"] == extracted
