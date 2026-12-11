# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade sequence interpretation with the Carbon-X checks pinned at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

from scorers import carbon_verify as carbon

LABEL = re.compile(r"^[ \t]*answer[ \t]*:[ \t]*(.+)$", re.IGNORECASE | re.MULTILINE)


ANSWER_TAG = re.compile(r"</?answer>", re.IGNORECASE)


def split_answer(reply: str, answer_format: str, task: str) -> tuple[str, str] | None:
    """Return the candidate and the preceding evidence in the row's requested format."""
    labels = list(LABEL.finditer(reply))
    tags = ANSWER_TAG.findall(reply)
    if tags:
        if answer_format == "line" or labels or tags != ["<answer>", "</answer>"] or not reply.endswith("</answer>"):
            return None
        evidence, _, rest = reply.partition("<answer>")
        return rest.removesuffix("</answer>"), evidence
    if labels:
        if answer_format == "tag" or len(labels) != 1 or labels[0].end() != len(reply):
            return None
        return labels[0][1], reply[: labels[0].start()]
    if answer_format != "plain":
        return None
    if task in {"multi_snv", "diff"}:
        # The difference grammar accepts one event per line.
        return reply, ""
    evidence, _, candidate = reply.rpartition("\n")
    return candidate, evidence


def score(reply: str, gold: dict, answer_format: str) -> float:
    if len(reply) > carbon.MAX_REPLY:
        return 0.0
    parsed = split_answer(re.sub("</?dna>", "", reply, flags=re.IGNORECASE).strip(), answer_format, gold["task"])
    if parsed is None:
        return 0.0
    candidate, evidence = parsed
    candidate = carbon.unwrap(candidate)
    if gold["answer"] == "out of range":
        correct = candidate.lower() == gold["answer"]
    else:
        correct = carbon.CHECKERS[gold["task"]](candidate, gold)
    if not correct:
        return 0.0
    seqs = [gold.get("seq") or gold.get("a") or gold.get("cds") or ""]
    seqs.extend(gold[k] for k in ("b", "edited", "clone") if gold.get(k))
    if evidence.strip() and seqs[0]:
        return float(carbon.claims_ok(evidence, seqs, gold.get("conv", "1-based"), gold))
    return 1.0


if __name__ == "__main__":
    config = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **config))
