# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode nonce_similarity: require a literal nonce prefix, then score SequenceMatcher similarity."""

from difflib import SequenceMatcher
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import NonceSimilaritySpec

PREFIX_HIT_RATE_METRIC = "prefix_hit_rate"


def validate_nonce_similarity(spec: NonceSimilaritySpec) -> None:
    empty_output_policy(spec)
    if not isinstance(spec.expected, str) or not isinstance(spec.nonce, str) or not spec.nonce:
        raise InvalidTask("nonce_similarity requires string expected text and a nonempty nonce")


def grade_nonce_similarity_candidate(spec: NonceSimilaritySpec, candidate: str) -> Reward:
    """Require the pinned nonce prefix after leading whitespace, then score SequenceMatcher ratio."""
    validate_nonce_similarity(spec)
    # Leading whitespace is the reasoning parser's, not the model's (a newline left after a closed think block).
    response = candidate.lstrip()
    hit = response.startswith(spec.nonce)
    score = (
        SequenceMatcher(None, response.removeprefix(spec.nonce), spec.expected.removeprefix(spec.nonce)).ratio()
        if hit
        else 0.0
    )
    return scored(score, metrics={"accuracy": score, PREFIX_HIT_RATE_METRIC: float(hit)})


def grade(spec: NonceSimilaritySpec, tests_dir: Path, workspace: Path) -> Reward:
    validate_nonce_similarity(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output", metrics={"accuracy": 0.0, PREFIX_HIT_RATE_METRIC: 0.0})
    return grade_nonce_similarity_candidate(spec, text)
