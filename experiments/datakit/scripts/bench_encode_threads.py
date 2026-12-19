# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark sequential and threaded SFT chat encoding on one machine.

Reads rows from a source's prepared training Parquet, encodes them with the pinned SFT tokenizer and
chat template the way the registration audit does, and reports wall time for both paths on the same
rows. Run in region beside the artifacts.
"""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from marin.datakit.sft_registration import (
    SftEvidenceReference,
    SftFileManifest,
    _encode_chat,
    _load_processor,
    read_pinned,
)
from rigging.filesystem.storage_path import StoragePath


def machine_cpus() -> dict:
    cpu_max = "/sys/fs/cgroup/cpu.max"
    return {
        "os_cpu_count": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_max": open(cpu_max).read().strip() if os.path.exists(cpu_max) else None,
    }


def encode_sequential(rows, processor, template) -> tuple[float, int]:
    start = time.perf_counter()
    tokens = 0
    for row in rows:
        tokens += len(_encode_chat(row, processor, template).input_ids)
    return time.perf_counter() - start, tokens


def encode_threaded(rows, processor, template, workers: int) -> tuple[float, int]:
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        encodings = list(pool.map(lambda row: _encode_chat(row, processor, template), rows))
    return time.perf_counter() - start, sum(len(encoding.input_ids) for encoding in encodings)


def pinned(reference: dict) -> bytes:
    return read_pinned(SftEvidenceReference.model_validate(reference))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, help="registration request JSON with tokenizer and template")
    parser.add_argument("--receipt", required=True, help="registration receipt whose output the rows come from")
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    request = json.loads(StoragePath(args.request).read_text())
    tokenizer = SftFileManifest.model_validate_json(pinned(request["tokenizer"]))
    template = pinned(request["chat_template"]).decode()
    processor = _load_processor(Path(tempfile.mkdtemp(prefix="bench-tokenizer-")), tokenizer, template)

    receipt = json.loads(StoragePath(args.receipt).read_text())
    training_manifest = SftFileManifest.model_validate_json(pinned(receipt["output_manifest"]))

    rows = []
    with StoragePath(training_manifest.files[0].uri).open("rb") as stream:
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=args.rows, columns=["messages", "input_ids"]):
            rows.extend(batch.to_pylist())
            if len(rows) >= args.rows:
                break
    rows = rows[: args.rows]

    print("machine", json.dumps(machine_cpus()), flush=True)
    print("rows", len(rows), "tokens", sum(len(row["input_ids"]) for row in rows), flush=True)

    # Warm the tokenizer so the first timed pass does not pay for lazy initialization.
    encode_sequential(rows[:2], processor, template)

    for repeat in range(args.repeats):
        sequential, sequential_tokens = encode_sequential(rows, processor, template)
        threaded, threaded_tokens = encode_threaded(rows, processor, template, args.workers)
        print(
            json.dumps(
                {
                    "repeat": repeat,
                    "sequential_s": round(sequential, 3),
                    "threaded_s": round(threaded, 3),
                    "speedup": round(sequential / threaded, 3),
                    "tokens": sequential_tokens,
                    "sequential_tokens_per_s": round(sequential_tokens / sequential),
                    "threaded_tokens_per_s": round(threaded_tokens / threaded),
                    "threads": args.workers,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
