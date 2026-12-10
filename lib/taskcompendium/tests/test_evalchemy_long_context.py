# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.candidate import grade_candidate
from verifyit.spec import NonceSimilaritySpec


@pytest.mark.parametrize("prefix", ["", "\n", "\n\n  "])
def test_mrcr_reply_is_graded_from_its_first_non_whitespace_character(prefix):
    spec = NonceSimilaritySpec(expected="NONCE a poem about tapirs", nonce="NONCE")
    reward = grade_candidate(spec, prefix + "NONCE a poem about tapirs", {})

    assert reward.detail["metrics"]["prefix_hit_rate"] == 1.0
    assert reward.detail["metrics"]["accuracy"] == 1.0


def test_mrcr_reply_without_the_nonce_scores_zero():
    spec = NonceSimilaritySpec(expected="NONCE a poem about tapirs", nonce="NONCE")
    reward = grade_candidate(spec, "\na poem about tapirs", {})

    assert reward.detail["metrics"] == {"accuracy": 0.0, "prefix_hit_rate": 0.0}
