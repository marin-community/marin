# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""N-gram decontamination against instruction-following evals and existing training prompts.

A candidate is contaminated when it shares any word n-gram (default 13) with a reference text, or
when a reference text of fewer than n words appears inside it whole. The reference sets are the
IFBench test prompts, IFEval prompts, MultiChallenge conversations and the prompts of the existing
V10.2 IF leaves that we can read.
"""

import gzip
import json
import re
from collections.abc import Iterable
from pathlib import Path

import pyarrow.parquet as pq

NORM_WORD = re.compile(r"[a-z0-9]+")


def norm_words(text: str) -> list[str]:
    return NORM_WORD.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class NgramIndex:
    """Set of reference n-grams plus short references matched as whole token runs."""

    def __init__(self, n: int = 13) -> None:
        self.n = n
        self.grams: set[tuple[str, ...]] = set()
        self.short: set[str] = set()
        self.sources: dict[str, int] = {}

    def add(self, texts: Iterable[str], source: str) -> None:
        count = 0
        for text in texts:
            toks = norm_words(text)
            if len(toks) >= self.n:
                self.grams |= ngrams(toks, self.n)
            elif len(toks) >= 6:
                self.short.add(" ".join(toks))
            count += 1
        self.sources[source] = self.sources.get(source, 0) + count

    def hits(self, text: str) -> bool:
        toks = norm_words(text)
        if any(g in self.grams for g in ngrams(toks, self.n)):
            return True
        if self.short:
            joined = f" {' '.join(toks)} "
            return any(f" {s} " in joined for s in self.short)
        return False


def ifbench_prompts(parquet: Path) -> list[str]:
    return [r["prompt"] for r in pq.read_table(parquet).to_pylist()]


def ifeval_prompts(jsonl: Path) -> list[str]:
    return [json.loads(line)["prompt"] for line in jsonl.open()]


def multichallenge_texts(parquet: Path) -> list[str]:
    out = []
    for r in pq.read_table(parquet).to_pylist():
        conv = r["conversation"]  # columnar: {"role": [...], "content": [...]}
        out.extend(conv["content"])  # every turn, assistant turns included
        out.append(r["target_question"])
    return out


def jsonl_texts(path: Path, field: str) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line)[field] for line in f]


def build_eval_index(ext: Path, n: int = 13) -> NgramIndex:
    """Index of every eval text under ``ext`` (the downloaded IFBench, IFEval and MultiChallenge files)."""
    index = NgramIndex(n)
    index.add(ifbench_prompts(ext / "ifbench/data/train-00000-of-00001.parquet"), "ifbench")
    index.add(ifeval_prompts(ext / "ifeval/ifeval_input_data.jsonl"), "ifeval")
    index.add(multichallenge_texts(ext / "multichallenge/data/test-00000-of-00001.parquet"), "multichallenge")
    return index
