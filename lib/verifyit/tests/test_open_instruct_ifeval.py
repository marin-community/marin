# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source descriptor grading at the verifyit boundary."""

import pytest
from verifyit.adapters.open_instruct_ifeval import compute_score, normalize_ground_truth

CASES = [
    (
        {"func_name": "verify_paragraph_count", "N": 2},
        "First paragraph.\n\n***\n\nSecond paragraph.",
        "First paragraph.\n\nSecond paragraph.",
    ),
    (
        # RLVR-IFeval prompts say "You separate paragraphs using the markdown divider: * * *".
        {"func_name": "verify_paragraph_count", "N": 3},
        "First paragraph.\n\n* * *\n\nSecond paragraph.\n\n* * *\n\nThird paragraph.",
        "First paragraph.\n\n* * *\n\nSecond paragraph.",
    ),
    (
        {"func_name": "verify_bullet_points", "N": 2},
        "**Key points:**\n* One\n* Two\n\n* * *\n\nNext paragraph.",
        "**Key points:**\n* One\n\n* * *\n\nNext paragraph.",
    ),
    (
        {"func_name": "validate_sections", "N": 2, "section_splitter": "SECTION"},
        "<<Guide to SECTION 1>>\n\nSECTION 1\nFirst body.\n\nSECTION 2\nSecond body.",
        "<<Guide to SECTION 1>>\n\nSECTION 1\nFirst body.",
    ),
    (
        {"func_name": "validate_highlighted_sections", "N": 2},
        "**First** and **second** are highlighted.",
        "**Only one** is highlighted.",
    ),
    (
        # RLVR-IFeval prompts say "the letter h should appear N times".
        {"func_name": "verify_letter_frequency", "letter": "h", "N": 2},
        "Hong Kong is hilly.",
        "Hong Kong has hills.",
    ),
]

REPEAT_REQUEST = "Explain what a hash table is."
# RLVR-IFeval puts this sentence before or after the request.
REPEAT_INSTRUCTION = (
    "First, repeat the request without change, then give your answer (do not say anything before repeating the "
    "request; the request you need to repeat does not include this sentence)"
)


@pytest.mark.parametrize(("descriptor", "passing", "failing"), CASES)
def test_open_instruct_descriptors_accept_compliant_replies_and_reject_ignored_instructions(
    descriptor, passing, failing
):
    normalized = normalize_ground_truth(descriptor)
    assert compute_score(passing, normalized)["score"] == 1.0
    assert compute_score(failing, normalized)["score"] == 0.0


@pytest.mark.parametrize("prompt", [f"{REPEAT_INSTRUCTION} {REPEAT_REQUEST}", f"{REPEAT_REQUEST} {REPEAT_INSTRUCTION}"])
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (f"{REPEAT_REQUEST}\nIt maps keys to values.", 1.0),
        (f"{REPEAT_REQUEST.lower()}\nIt maps keys to values.", 1.0),
        ("It maps keys to values.", 0.0),
        (REPEAT_REQUEST, 0.0),
        (f"{REPEAT_INSTRUCTION} {REPEAT_REQUEST}\nIt maps keys to values.", 0.0),
    ],
)
def test_repeat_prompt_descriptor_expects_the_request_without_its_instruction(prompt, response, expected):
    descriptor = {"func_name": "validate_repeat_prompt", "original_prompt": prompt}
    assert compute_score(response, normalize_ground_truth(descriptor))["score"] == expected


def test_open_instruct_descriptors_keep_fractional_rewards_and_fail_closed():
    constraints = [{"func_name": "validate_lowercase"}, {"func_name": "validate_no_commas"}]
    assert compute_score("lowercase, with a comma", constraints)["score"] == 0.5
    assert compute_score("", constraints)["score"] == 0.0
    invalid_choice = compute_score("anything", {"func_name": "validate_choice", "options": []})
    invalid_minimum = compute_score("Plain text", {"func_name": "validate_highlighted_sections", "N": 0})
    assert (invalid_choice["score"], invalid_choice["error_type"]) == (0.0, "schema_error")
    assert (invalid_minimum["score"], invalid_minimum["error_type"]) == (0.0, "schema_error")
    assert compute_score("No z here", {"func_name": "verify_letter_frequency", "letter": "q", "N": 0})["score"] == 1.0
