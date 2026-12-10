# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find the Goedel-Prover-V3-train rows that state a problem of the frozen Lean eval set, and write
``goedel_prover_v3_overlap.json``.

A row overlaps an eval problem when their theorem statements are the same text once comments,
whitespace and binder names are removed, or when its informal text shares at least ``THRESHOLD`` of
the eval problem's five-token shingles (Jaccard similarity) — the same tests ``eval_overlap.py``
applies to NuminaMath-LEAN. The trajectories carry no informal text of their own: a ``numina/<uuid>``
key borrows the pinned NuminaMath-LEAN row's problem, and every other key is compared by statement
only. Run it from a Marin checkout against the pinned inputs::

    uv run python -m experiments.post_training.task_curation.datasets.lean.goedel_overlap \\
        iter1/train.parquet iter2/train.parquet --numina train-00000-of-00001.parquet \\
        --minif2f Test.lean Valid.lean --proofnet proofnet-verified.jsonl \\
        --putnam putnam.json --imo lean_proof_bench_v2.csv

Each output line is one match; the file records each input's URL and SHA-256 and the overlapping keys.
Rerun it, and bump the recipe's ``version``, when an eval set or the extraction changes, since newly
extracted statements can state a held-out problem.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    PINNED_INPUTS,
    THRESHOLD,
    eval_problems,
    overlaps,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    EVAL_OVERLAP_FILE,
    ITERATIONS,
    PROTECTED_DECLARATION,
    REPO,
    REVISION,
    _extract_main_lean,
)

NUMINA_KEY_PREFIX = "numina/"

DOCSTRING = re.compile(r"/--\s*(.*?)\s*-/", re.DOTALL)


def pinned_inputs() -> dict[str, str]:
    """The URL each input comes from, keyed by ``<iteration>/train.parquet`` or the file's name."""
    urls = {
        f"{iteration}/train.parquet": f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{iteration}/train.parquet"
        for iteration in ITERATIONS
    }
    urls.update(PINNED_INPUTS)
    return urls


def numina_problems(path: Path) -> dict[str, str]:
    """Each pinned NuminaMath-LEAN row's informal problem, by uuid."""
    return {row["uuid"]: row["problem"] or "" for row in pq.read_table(path).to_pylist()}


def train_rows(paths: list[Path], informal: dict[str, str]) -> list[dict]:
    """Each convertible segment-0 row of the pinned train splits, deduplicated by its key.

    Rows whose ``Main.lean`` the converter cannot slice are already rejected as ``missing_main_lean``
    and carry no statement to compare. A docstring above the protected declaration is the informal
    text when the key names no pinned Numina row.
    """
    rows: dict[str, dict] = {}
    for path in paths:
        for parquet_row in pq.read_table(path).to_pylist():
            if parquet_row.get("segment") != 0:
                continue
            key = parquet_row.get("key")
            if not isinstance(key, str) or key in rows:
                continue
            prompt = next((m.get("content", "") for m in parquet_row["messages"] if m.get("role") == "user"), "")
            target = PROTECTED_DECLARATION.search(prompt)
            extracted = _extract_main_lean(parquet_row["messages"], target.group(1)) if target else None
            if extracted is None:
                continue
            prefix, formal_statement = extracted
            if key.startswith(NUMINA_KEY_PREFIX):
                problem = informal.get(key[len(NUMINA_KEY_PREFIX) :], "")
            else:
                docstrings = DOCSTRING.findall(prefix)
                problem = docstrings[-1].strip() if docstrings else ""
            rows[key] = {"uuid": key, "formal_statement": formal_statement, "problem": problem}
    return list(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("train", type=Path, nargs=len(ITERATIONS))
    parser.add_argument("--numina", type=Path, required=True)
    parser.add_argument("--minif2f", type=Path, nargs="+", required=True)
    parser.add_argument("--proofnet", type=Path, required=True)
    parser.add_argument("--putnam", type=Path, required=True)
    parser.add_argument("--imo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EVAL_OVERLAP_FILE)
    args = parser.parse_args()
    rows = train_rows(list(args.train), numina_problems(args.numina))
    found = overlaps(rows, eval_problems(args.minif2f, args.proofnet, args.putnam, args.imo))
    for match in found:
        print(json.dumps(match))
    inputs = [*args.train, args.numina, *args.minif2f, args.proofnet, args.putnam, args.imo]
    urls = pinned_inputs()
    if unknown := [path for path in inputs if _input_key(path) not in urls]:
        parser.error(f"not a pinned input: {[str(path) for path in unknown]}")
    record = {
        "inputs": {
            _input_key(path): {"url": urls[_input_key(path)], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in inputs
        },
        "threshold": THRESHOLD,
        "overlapping": sorted({match["uuid"] for match in found}),
    }
    args.output.write_text(json.dumps(record, indent=1) + "\n")


def _input_key(path: Path) -> str:
    """The pinned-input key for a train split or an eval file."""
    return f"{path.parent.name}/{path.name}" if path.suffix == ".parquet" and path.name == "train.parquet" else path.name


if __name__ == "__main__":
    main()
