# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""lm-eval's ``gsm8k_cot_llama`` filters and exact-match metric (lm-evaluation-harness v0.4.12, MIT)."""

import re
from collections.abc import Mapping
from typing import Any

from verifyit.adapters.completion import final_text
from verifyit.grade import Reward, scored

# lm-eval applies the task's ``until`` after stripping inline reasoning.
UNTIL = ("<|eot_id|>", "<|start_header_id|>user<|end_header_id|>", "Q:", "</s>", "<|im_end|>")
FILTERS = {
    "strict-match": re.compile(r"The final answer is ((-?[$0-9.,]{2,})|(-?[0-9]+))"),
    "flexible-extract": re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)"),
}
REGEXES_TO_IGNORE = (",", r"\$", "(?s).*#### ", r"\.$")
FALLBACK = "[invalid]"


def _until(response: str) -> str:
    for stop in UNTIL:
        response = response.split(stop)[0]
    return response


def _last_match(pattern: re.Pattern[str], response: str) -> str:
    """The regex filter with ``group_select: -1``: the first nonempty group of the last match."""
    matches = pattern.findall(response)
    if not matches:
        return FALLBACK
    groups = [group for group in matches[-1] if group]
    return groups[0].strip() if groups else FALLBACK


def _normalized(value: str) -> str:
    """``exact_match`` with ``ignore_case`` and each ignored regex removed in order."""
    for pattern in REGEXES_TO_IGNORE:
        value = re.sub(pattern, "", value)
    return value.lower()


def grade_gsm8k_cot_llama(document: Mapping[str, Any], response: str) -> Reward:
    expected = document["answer"].split("####")[-1].strip()
    response = _until(final_text(response))
    extracted = {name: _last_match(pattern, response) for name, pattern in FILTERS.items()}
    metrics = {
        f"exact_match,{name}": float(_normalized(value) == _normalized(expected)) for name, value in extracted.items()
    }
    return scored(metrics["exact_match,strict-match"], metrics=metrics, extracted=extracted)
