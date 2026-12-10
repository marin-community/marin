# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Basic DNA reward adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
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


def _basic_dna_key(answer: str, task_type: str) -> str:
    # Carbon's tokenizer wraps DNA runs in <dna> tags, which the reference answers do not have
    answer = re.sub(r"</?dna>", "", answer, flags=re.IGNORECASE).strip().rstrip(".").strip()
    if task_type in BASIC_DNA_SEQUENCE_TASKS:
        answer = re.sub(r"\s|-|5'|3'", "", answer).upper()
        # The reference mixes RNA and DNA spellings of the anticodon; T and U stay distinct for transcription
        return answer.replace("U", "T") if task_type == "trna_anticodon_3to5" else answer
    answer = re.sub(r"\s+", " ", answer).casefold()
    if task_type == "restriction_enzyme_identity":
        return ",".join(sorted(name.strip() for name in re.split(r",|\band\b", answer) if name.strip()))
    if task_type == "nr_spacing":
        # The question asks for the receptor pair, which follows from the direct-repeat spacing
        pair, spacing = re.search(r"\w+/rxr", answer), re.findall(r"\bdr\s*(\d+)", answer)
        return f"{pair.group() if pair else ''}@dr{spacing[-1] if spacing else ''}"
    if task_type == "mutation_effect":
        # The rest of the sentence restates the consensus, whose IUPAC N the DNA tokenizer cannot write
        if re.match(r"binding (?:likely )?retained", answer):
            return "retained"
        position = re.match(r"reduced\b.*?\bposition (\d+)", answer)
        return f"reduced@{position.group(1)}" if position else answer
    return re.sub(r"(?<=\d)\s*(?:°?\s*c|amino acids?)$", "", answer)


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
        # These upstream normalizers extract part of a sentence. A bare reply must match the whole answer.
        if task_type in {"mutation_effect", "nr_spacing"}:
            return float(candidate.casefold().rstrip(".") == answer_text.casefold().rstrip("."))
    actual = _basic_dna_key(candidate, task_type)
    expected = _basic_dna_key(answer_text, task_type)
    try:
        return float(abs(float(actual.removesuffix("%")) - float(expected.removesuffix("%"))) <= 0.05)
    except ValueError:
        return float(actual == expected)


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **reference))
