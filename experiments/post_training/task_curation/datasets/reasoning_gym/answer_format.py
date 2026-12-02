# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submission instructions shared by the Reasoning Gym curation sources."""

from types import MappingProxyType

from taskcompendium.models import PlainText

ANSWER_CONTENT = MappingProxyType(
    {
        "ab": "the final state as space-separated tokens",
        "caesar_cipher": "the decrypted text",
        "game_of_life": "the final grid as a JSON array of rows",
        "game_of_life_halting": "True or False",
        "puzzle24": "one arithmetic expression that uses each given number exactly once and evaluates to 24",
        "word_sorting": "the sorted words as a comma-separated list",
    }
)


def reasoning_gym_answer_format(dataset: str) -> PlainText:
    """Use the puzzle's own format instructions for datasets without an override."""
    answer = ANSWER_CONTENT.get(dataset, "the final answer in the format requested by the question")
    return PlainText(instruction=f"Reply with only {answer}. Omit explanations, answer labels, and Markdown fences.")
