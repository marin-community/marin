# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find the NuminaMath-LEAN rows that state a problem of the frozen Lean eval set, and write ``eval_overlap.json``.

A row overlaps an eval problem when their theorem statements are the same text once comments,
whitespace and binder names are removed, or when their informal problems share at least ``THRESHOLD`` of their
five-token shingles (Jaccard similarity). The second test catches the same competition problem stated
differently in Lean. Its threshold is low on purpose: between 0.2 and 0.5 about half the matches are the
same problem reworded and the rest are other problems on the same template, which costs a few training
rows. It cannot see an eval problem without informal text (miniF2F leaves some theorems without a
docstring). Run it from a Marin checkout against the files in ``PINNED_INPUTS``::

    uv run python -m experiments.post_training.task_curation.datasets.lean.eval_overlap \\
        train-00000-of-00001.parquet --minif2f Test.lean Valid.lean --proofnet proofnet-verified.jsonl \\
        --putnam putnam.json --imo lean_proof_bench_v2.csv

Each output line is one match; the file records each input's URL and SHA-256 and the overlapping uuids.
"""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.lean.lean_grade import TARGET_NAME, without_comments
from experiments.post_training.task_curation.datasets.lean.numina import (
    EVAL_OVERLAP_FILE,
    NUMINA_FILE,
    NUMINA_REVISION,
    is_human_proof_row,
)
from experiments.post_training.task_curation.datasets.lean.proofs import PROOFNET_VERIFIED_REVISION

MINIF2F_REVISION = "f0a20e14c1eeccd859d51bb4c2b3ee487889c303"
PUTNAMBENCH_REVISION = "f423c173cef31a61fc3e69cbe606c8bc31fcb229"
IMO_BENCH_REVISION = "80b2527a0b4e4bfc6a8b28825fadbdcfdd6048a1"
NUMINA_TRAIN_FILE = "train-00000-of-00001.parquet"

PINNED_INPUTS = {
    NUMINA_TRAIN_FILE: (
        f"https://huggingface.co/datasets/project-numina/NuminaMath-LEAN/resolve/{NUMINA_REVISION}/{NUMINA_FILE}"
    ),
    "Test.lean": f"https://raw.githubusercontent.com/google-deepmind/miniF2F/{MINIF2F_REVISION}/MiniF2F/Test.lean",
    "Valid.lean": f"https://raw.githubusercontent.com/google-deepmind/miniF2F/{MINIF2F_REVISION}/MiniF2F/Valid.lean",
    "proofnet-verified.jsonl": (
        "https://huggingface.co/datasets/marcusm117/ProofNet-Verified/resolve/"
        f"{PROOFNET_VERIFIED_REVISION}/proofnet-verified.jsonl"
    ),
    "putnam.json": (
        f"https://raw.githubusercontent.com/trishullab/PutnamBench/{PUTNAMBENCH_REVISION}/informal/putnam.json"
    ),
    "lean_proof_bench_v2.csv": (
        f"https://raw.githubusercontent.com/google-deepmind/superhuman/{IMO_BENCH_REVISION}/imobench/lean_proof_bench_v2.csv"
    ),
}
"""Where each input comes from, by file name: the dataset, then miniF2F as DeepMind maintains it, the
ProofNet-Verified source, PutnamBench's informal statements and IMO-LeanProofBench's problems and Lean files."""

REVIEWED_OVERLAPS = {
    "62e924b4-6d70-563a-9c8e-191a2c7a2396": "IMO-LeanProofBench:PB-Basic-003",
}
"""Rows that state an eval problem but pass both tests, found by reading the pairs: this one is Balkan MO 2023 P1
with ``x, y`` for ``a, b`` and the two sides swapped (Jaccard 0.1). They are added to the overlap as they are."""

THRESHOLD = 0.2
SHINGLE = 5
DECLARATION = re.compile(rf"^[ \t]*(?:theorem|lemma)\s+(?P<name>{TARGET_NAME.pattern})", re.MULTILINE)
PROOF_START = re.compile(r"(?s)^(?P<type>.*?):=")
"""A statement runs through its first ``:=``; a tactic block or a term proof follows."""
BINDER_NAMES = re.compile(r"[({\[⦃]\s*(?P<names>[^:()\[\]{}⦃⦄]+?)\s*:")
"""The names a binder group introduces, as in ``(a b : Nat)``."""
IDENTIFIER = re.compile(r"[^\W\d]\w*'*")
TOKEN = re.compile(r"\\[a-z]+|[^\W_]+|[=+*/<>^-]")
LATEX_LAYOUT = re.compile(r"\\(?:left|right|displaystyle|quad|qquad|textbf|mathrm|textrm|text|operatorname)\b")


def statement_key(declaration: str) -> str | None:
    """The last theorem's binders and type, comment-free, with its binder names numbered in order and no
    whitespace, so that statements that differ only in names and spacing agree."""
    body = without_comments(declaration)
    found = list(DECLARATION.finditer(body))
    match = PROOF_START.match(body[found[-1].end() :]) if found else None
    if match is None:
        return None
    text = match["type"]
    names = [name for group in BINDER_NAMES.finditer(text) for name in group["names"].split()]
    for index, name in enumerate(dict.fromkeys(name for name in names if IDENTIFIER.fullmatch(name))):
        text = re.sub(rf"(?<![\w.']){re.escape(name)}(?![\w'])", f"#{index}", text)
    return "".join(text.split())


def shingles(text: str) -> frozenset[tuple[str, ...]]:
    text = LATEX_LAYOUT.sub(" ", unicodedata.normalize("NFKC", text).casefold().replace(r"\dfrac", r"\frac"))
    tokens = TOKEN.findall(text)
    return frozenset(zip(*(tokens[i:] for i in range(SHINGLE)), strict=False))


def lean_problems(path: Path) -> list[dict]:
    """Each theorem of a miniF2F file with its docstring, the informal problem."""
    text = path.read_text()
    starts = list(DECLARATION.finditer(text))
    problems = []
    for index, start in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        before = text[: start.start()].rstrip()
        informal = before[before.rfind("/--") + 3 : -2] if before.endswith("-/") else ""
        problems.append({"eval": f"miniF2F:{start['name']}", "formal": text[start.start() : end], "informal": informal})
    return problems


def eval_problems(minif2f: list[Path], proofnet: Path, putnam: Path, imo: Path) -> list[dict]:
    problems = [problem for path in minif2f for problem in lean_problems(path)]
    for line in proofnet.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            problems.append(
                {"eval": f"ProofNet:{row['name']}", "formal": row["formal_stmt"], "informal": row["informal_stmt"]}
            )
    for row in json.loads(putnam.read_text()):
        problems.append(
            {"eval": f"PutnamBench:{row['problem_name']}", "formal": "", "informal": row["informal_statement"]}
        )
    with imo.open(newline="") as handle:
        for row in csv.DictReader(handle):
            problems.append(
                {
                    "eval": f"IMO-LeanProofBench:{row['Problem ID']}",
                    "formal": row["Lean Statement"],
                    "informal": row["Problem"],
                }
            )
    return problems


def overlaps(rows: list[dict], problems: list[dict]) -> list[dict]:
    """Every (row, eval problem) pair with the same statement or similar informal text."""
    by_statement, by_shingle, grams = defaultdict(set), defaultdict(set), []
    for index, problem in enumerate(problems):
        if key := statement_key(problem["formal"]):
            by_statement[key].add(index)
        grams.append(shingles(problem["informal"]))
        for gram in grams[-1]:
            by_shingle[gram].add(index)
    found = []
    for row in rows:
        same = by_statement.get(statement_key(row["formal_statement"]) or "", set())
        own = shingles(row["problem"] or "")
        shared = defaultdict(int)
        for gram in own:
            for index in by_shingle.get(gram, ()):
                shared[index] += 1
        similar = {index: count / (len(own) + len(grams[index]) - count) for index, count in shared.items()}
        for index in sorted(same | {index for index, value in similar.items() if value >= THRESHOLD}):
            match = {"uuid": row["uuid"], "eval": problems[index]["eval"], "same_statement": index in same}
            found.append({**match, "jaccard": round(similar.get(index, 0.0), 3)})
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("numina", type=Path)
    parser.add_argument("--minif2f", type=Path, nargs="+", required=True)
    parser.add_argument("--proofnet", type=Path, required=True)
    parser.add_argument("--putnam", type=Path, required=True)
    parser.add_argument("--imo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EVAL_OVERLAP_FILE)
    args = parser.parse_args()
    rows = [row for row in pq.read_table(args.numina).to_pylist() if is_human_proof_row(row, None)]
    scan(
        rows,
        eval_problems(args.minif2f, args.proofnet, args.putnam, args.imo),
        [args.numina, *args.minif2f, args.proofnet, args.putnam, args.imo],
        PINNED_INPUTS,
        args.output,
        reviewed=REVIEWED_OVERLAPS,
    )


def scan(
    rows: list[dict],
    problems: list[dict],
    inputs: list[Path],
    pinned: Mapping[str, str],
    output: Path,
    *,
    input_key: Callable[[Path], str] = Path.name,
    reviewed: Mapping[str, str] = {},
) -> list[dict]:
    """Print every (row, eval problem) match and write the pinned-input record; return the matches.

    ``input_key`` names each input in the record; pass it when several inputs share a basename.
    """
    found = overlaps(rows, problems)
    for match in found:
        print(json.dumps(match))
    if unknown := [path for path in inputs if input_key(path) not in pinned]:
        raise SystemExit(f"not a pinned input: {[str(path) for path in unknown]}")
    record = {
        "inputs": {
            input_key(path): {"url": pinned[input_key(path)], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in inputs
        },
        "threshold": THRESHOLD,
        "reviewed": dict(reviewed),
        "overlapping": sorted({match["uuid"] for match in found} | reviewed.keys()),
    }
    output.write_text(json.dumps(record, indent=1) + "\n")
    return found


if __name__ == "__main__":
    main()
