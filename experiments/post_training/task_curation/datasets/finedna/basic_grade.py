# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Basic DNA reward adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from decimal import Decimal
from pathlib import Path

ANSWER_LINE = re.compile(r"[ \t]*answer[ \t]*:[ \t]*(.+)", re.IGNORECASE)
BASIC_DNA_SEQUENCE_TASKS = {
    "aligned_complement",
    "bisulfite_conversion",
    "mirna_seed_extraction",
    "protospacer_extraction",
    "reverse_complement",
    "transcription_coding",
    "transcription_template",
    "trna_anticodon_3to5",
}


NUMERIC_ANSWER = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(%|°?\s*c|amino acids?)?")
TEMPERATURE_TASKS = {"long_oligo_tm", "primer_tm_delta", "wallace_tm"}


def _normalized(answer: str) -> str:
    answer = re.sub(r"</?dna>", "", answer, flags=re.IGNORECASE)
    return " ".join(answer.split()).casefold().removesuffix(".").strip()


def _numeric_match(candidate: str, expected: re.Match[str], task_type: str) -> bool:
    actual = NUMERIC_ANSWER.fullmatch(candidate)
    if actual is None:
        return False
    unit = actual[2]
    if task_type == "gc_content" or task_type in TEMPERATURE_TASKS:
        allowed_units = {"%"} if task_type == "gc_content" else {"c", "°c"}
        if unit and unit.replace(" ", "") not in allowed_units:
            return False
        return abs(Decimal(actual[1]) - Decimal(expected[1])) <= Decimal("0.05")
    if unit and (task_type != "orf_amino_acid_count" or unit not in {"amino acid", "amino acids"}):
        return False
    return Decimal(actual[1]) == Decimal(expected[1])


def _matches(candidate: str, expected: str, task_type: str) -> bool:
    candidate, expected = _normalized(candidate), _normalized(expected)
    if candidate == expected:
        return True
    if task_type in BASIC_DNA_SEQUENCE_TASKS:
        start, end = ("3'", "5'") if task_type in {"aligned_complement", "trna_anticodon_3to5"} else ("5'", "3'")
        candidate, expected = (
            re.sub(r"[\s-]", "", text.replace("\N{PRIME}", "'").replace("\N{RIGHT SINGLE QUOTATION MARK}", "'"))
            .removeprefix(start)
            .removesuffix(end)
            for text in (candidate, expected)
        )
        if task_type == "trna_anticodon_3to5":
            return candidate.replace("u", "t") == expected.replace("u", "t")
        return candidate == expected
    if task_type == "first_atg_frame":
        return candidate.removeprefix("frame ") == expected.removeprefix("frame ")
    if task_type == "splice_phase":
        return candidate.removeprefix("phase ") == expected.removeprefix("phase ")
    if task_type == "restriction_enzyme_identity":
        return re.split(r"\s*(?:,|\band\b)\s*", candidate) == re.split(r"\s*,\s*", expected)
    if task_type == "nr_spacing":
        # The keys can spell out several receptor pairs and end with the direct-repeat spacing.
        short = re.fullmatch(r"(\w+/rxr)(?:\s*\(dr\s*([0-9]+)\)|\s+dr\s*([0-9]+))?", candidate)
        if short is None or short[1] not in re.findall(r"\b\w+/rxr\b", expected):
            return False
        spacing = short[2] or short[3]
        return spacing is None or expected.endswith(f"(dr{spacing})")
    if task_type == "mutation_effect":
        effect = expected.partition(",")[0]
        return candidate in {effect, effect.replace("likely ", "")}
    number = NUMERIC_ANSWER.fullmatch(expected)
    return number is not None and _numeric_match(candidate, number, task_type)


def score(reply: str, answer_text: str, task_type: str, requires_label: bool, requires_work: bool) -> float:
    before, _, last_line = reply.rstrip().rpartition("\n")
    match = ANSWER_LINE.fullmatch(last_line)
    if requires_work and not before.strip():
        return 0.0
    if match:
        candidate = match[1].strip()
    elif requires_label:
        return 0.0
    else:
        candidate = last_line.strip() if requires_work else reply.strip()
    return float(_matches(candidate, answer_text, task_type))


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **reference))
