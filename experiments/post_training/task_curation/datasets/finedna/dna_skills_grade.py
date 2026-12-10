# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade sequence interpretation with the Carbon-X checks pinned at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

from scorers import carbon_verify as carbon

LABEL = re.compile(r"^[ \t]*answer[ \t]*:[ \t]*(.+)$", re.IGNORECASE | re.MULTILINE)


def score(reply: str, gold: dict, answer_format: str) -> float:
    if len(reply) > carbon.MAX_REPLY:
        return 0.0
    reply = re.sub("</?dna>", "", reply, flags=re.IGNORECASE).strip()
    labels = list(LABEL.finditer(reply))
    if re.search("</?answer>", reply, re.IGNORECASE):
        evidence, tag, rest = reply.partition("<answer>")
        if (
            answer_format == "line"
            or labels
            or not tag
            or not rest.endswith("</answer>")
            or len(re.findall("</?answer>", reply, re.IGNORECASE)) != 2
        ):
            return 0.0
        candidate = rest.removesuffix("</answer>")
    elif len(labels) == 1 and labels[0].end() == len(reply) and answer_format != "tag":
        candidate = labels[0][1]
        evidence = reply[: labels[0].start()]
    elif answer_format == "plain" and not labels:
        evidence, _, candidate = reply.rpartition("\n")
        if not evidence or gold["task"] in {"multi_snv", "diff"}:
            candidate, evidence = reply, ""
    else:
        return 0.0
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
