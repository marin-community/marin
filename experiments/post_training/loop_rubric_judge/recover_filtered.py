# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover preserved single-turn outputs whose training loss mask was erased."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.loop_rubric_judge.judge import MODEL, MODEL_REVISION
from experiments.post_training.loop_rubric_judge.score import (
    ScoringInput,
    TraceIdentity,
    endpoint_connection,
    score_input,
)
from experiments.post_training.loop_rubric_judge.sources import retained_record
from experiments.post_training.loop_rubric_judge.trace_input import Decoder, retained_trace
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI


def recovered_row(
    row: dict, decoder: Decoder, tokenizer: PreTrainedTokenizerBase, connections: list[JudgeConnection]
) -> dict | None:
    """Judge only a previously withheld trace with newly recoverable sampled tokens."""
    if row["reward"] is not None or row["generated_tokens"] != 0 or row["error"] != "incomplete_or_over_budget_input":
        return None
    source = row["source"]
    record = retained_record(source["uri"], source["member"])
    if record["record_id"] != source["record_id"]:
        raise ValueError("frozen retained source identity changed")
    trace = retained_trace(record, decoder)
    if not trace.complete or not trace.generated_tokens:
        return None
    identity = TraceIdentity(**{field: row[field] for field in ("series", "run", "arm", "rollout_id", "attempt_id")})
    if identity.key != row["key"]:
        raise ValueError("stored trace identity differs from its key")
    connection = connections[int(identity.key[:16], 16) % len(connections)]
    return score_input(ScoringInput(identity, trace, source, None), connection, tokenizer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--backup", required=True)
    parser.add_argument("--endpoint", nargs="+", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--run-contains", default="")
    args = parser.parse_args()
    if args.backup.rstrip("/") == args.input.rstrip("/") or args.backup.startswith(args.input.rstrip("/") + "/"):
        raise ValueError("recovery backups must be outside the canonical result root")
    decoder = AutoTokenizer.from_pretrained(MOCHI_TOKENIZER_URI, revision=MOCHI_TOKENIZER_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    connections = [endpoint_connection(endpoint) for endpoint in args.endpoint]
    fs, base = filesystem_for(args.input)
    backup_fs, backup_base = filesystem_for(args.backup)
    keys = sorted(fs.find(base))
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for coverage_key in (key for key in keys if key.endswith("/coverage.json")):
            coverage = json.loads(fs.cat(coverage_key))
            run = coverage["run"]
            if "unique_records" not in run or args.run_contains not in run["run"]:
                continue
            if not coverage["coverage_complete"]:
                raise ValueError("recovery requires a completed source scan")
            run_base = coverage_key.removesuffix("/coverage.json")
            totals = Counter()
            recovered = 0
            for key in (key for key in keys if key.startswith(run_base + "/part-") and key.endswith(".jsonl.gz")):
                original = fs.cat(key)
                rows = [json.loads(line) for line in gzip.decompress(original).splitlines()]
                replacements = list(pool.map(lambda row: recovered_row(row, decoder, tokenizer, connections), rows))
                changed = sum(row is not None for row in replacements)
                if changed:
                    backup_key = backup_base + "/" + key.removeprefix(base + "/")
                    if backup_fs.exists(backup_key):
                        if backup_fs.cat(backup_key) != original:
                            raise ValueError("recovery backup differs from the original shard")
                    else:
                        backup_fs.pipe(backup_key, original)
                    rows = [
                        replacement if replacement is not None else row
                        for row, replacement in zip(rows, replacements, strict=True)
                    ]
                    content = "".join(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
                    ).encode()
                    fs.pipe(key, gzip.compress(content, mtime=0))
                    recovered += changed
                totals["attempted"] += len(rows)
                totals["scored"] += sum(row["reward"] is not None for row in rows)
                totals["negative"] += sum(row["reward"] is not None and row["reward"] < 0 for row in rows)
                totals["archived_105"] += sum(row["archived_105_source"] is not None for row in rows)
            coverage["results"].update(totals)
            fs.pipe(coverage_key, json.dumps(coverage).encode())
            fs.pipe(run_base + "/summary.json", json.dumps(dict(totals)).encode())
            if recovered:
                fs.pipe(
                    run_base + "/recovered-filtered.json",
                    json.dumps(
                        {"recovered_this_execution": recovered, "backup": args.backup, "results": dict(totals)}
                    ).encode(),
                )
            print(json.dumps({"run": run["run"], "recovered_inputs": recovered, **totals}), flush=True)


if __name__ == "__main__":
    main()
