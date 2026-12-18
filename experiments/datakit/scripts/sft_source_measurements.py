# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure a registered row-partitioned SFT source: token lengths, problems, and release overlap.

The source is a Nemotron math-proofs export: rows carry ``metadata.data_type`` and
``metadata.problem``, and comparison releases carry a top-level ``problem``. ``tokens`` reads the
registered rendered artifacts with the pinned SFT tokenizer; ``problems`` streams the pinned raw
download and each comparison release. Run in region, beside the bucket that holds the artifacts.
"""

import argparse
import hashlib
import json
import os
import statistics
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from levanter.tokenizers import load_tokenizer
from marin.datakit.sft_registration import SftFileManifest
from marin.datakit.sft_sources import all_sft_sources
from rigging.filesystem.storage_path import StoragePath
from zephyr.readers import open_file

TOKEN_LIMITS = (131_072, 262_144)


def problem_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def tokenizer_from_manifest(manifest_path: str):
    manifest = SftFileManifest.model_validate_json(StoragePath(manifest_path).read_bytes())
    root = Path(tempfile.mkdtemp(prefix="sft-measure-tokenizer-"))
    for reference in manifest.files:
        (root / StoragePath(reference.uri).name).write_bytes(StoragePath(reference.uri).read_bytes())
    return load_tokenizer(str(root))


def data_files(root: str, suffix: str) -> list[StoragePath]:
    """Every file with *suffix* under *root*, skipping the dot-directories of bookkeeping files."""
    base = StoragePath(root)
    return sorted(
        (
            directory / name
            for directory, _, names in base.walk()
            for name in names
            if name.endswith(suffix)
            and not any(part.startswith(".") for part in StoragePath(directory / name).relative_to(base).split("/"))
        ),
        key=str,
    )


def rendered_token_lengths(rendered_root: str, tokenizer, workers: int) -> list[int]:
    shards = data_files(rendered_root, ".parquet")

    def read_shard(path):
        with path.open("rb") as stream:
            table = pq.read_table(stream, columns=["text"])
        return [len(tokenizer.encode(text)) for text in table.column("text").to_pylist()]

    lengths: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for shard_lengths in pool.map(read_shard, shards):
            lengths.extend(shard_lengths)
    return lengths


def partitions_of(source: str) -> list[str]:
    return sorted(name for name in all_sft_sources() if name == source or name.startswith(f"{source}/"))


def measure_tokens(args) -> dict:
    sources = all_sft_sources()
    tokenizer = tokenizer_from_manifest(args.tokenizer_manifest)
    report: dict = {"token_limits": list(TOKEN_LIMITS), "partitions": {}}
    for name in partitions_of(args.source):
        if args.partition and name.rsplit("/", 1)[-1] not in args.partition:
            continue
        lengths = rendered_token_lengths(sources[name].rendered.output_path, tokenizer, args.workers)
        lengths.sort()
        report["partitions"][name] = {
            "rows": len(lengths),
            "tokens_total": sum(lengths),
            "median": statistics.median(lengths),
            "p95": lengths[min(len(lengths) - 1, int(len(lengths) * 0.95))],
            "max": lengths[-1],
            **{
                f"share_over_{limit}": round(sum(length > limit for length in lengths) / len(lengths), 6)
                for limit in TOKEN_LIMITS
            },
        }
        print(json.dumps({"progress": name, **report["partitions"][name]}), flush=True)
    return report


def v3_problem_sets(download_root: str, workers: int) -> dict[str, dict]:
    files = data_files(download_root, ".jsonl")

    decoder = msgspec.json.Decoder()

    def read_file(path):
        local: dict[str, dict] = defaultdict(lambda: {"rows": 0, "problems": set()})
        with open_file(str(path), "rt") as stream:
            for line_number, line in enumerate(stream, start=1):
                record = decoder.decode(line)
                metadata = record.get("metadata")
                if not isinstance(metadata, dict) or not metadata.get("data_type") or not metadata.get("problem"):
                    print(f"skipping untyped row {path}:{line_number}", flush=True)
                    local["untyped"]["rows"] += 1
                    continue
                local[metadata["data_type"]]["rows"] += 1
                local[metadata["data_type"]]["problems"].add(problem_digest(metadata["problem"]))
        return local

    combined: dict[str, dict] = defaultdict(lambda: {"rows": 0, "problems": set()})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local in pool.map(read_file, files):
            for data_type, values in local.items():
                combined[data_type]["rows"] += values["rows"]
                combined[data_type]["problems"] |= values["problems"]
    return combined


def problem_set(path: str) -> set[str]:
    problems = set()
    with open(path) as stream:
        for line in stream:
            problem = json.loads(line).get("problem")
            if problem:
                problems.add(problem_digest(problem))
    return problems


def release_problems(release: str) -> set[str]:
    dataset, revision = release.rsplit("@", 1)
    return problem_set(hf_hub_download(dataset, "data/train.jsonl", repo_type="dataset", revision=revision))


def measure_problems(args) -> dict:
    sources = all_sft_sources()
    per_type = v3_problem_sets(sources[partitions_of(args.source)[0]].chat_steps[0].output_path, args.workers)
    releases = {release.rsplit("@", 1)[0]: release_problems(release) for release in args.compare}
    untyped_rows = per_type.pop("untyped", {"rows": 0})["rows"]
    all_problems: set[str] = set()
    partitions: dict = {}
    for data_type, values in per_type.items():
        all_problems |= values["problems"]
        partitions[f"{args.source}/{data_type}"] = {
            "raw_rows": values["rows"],
            "unique_problems": len(values["problems"]),
            "rows_per_problem": round(values["rows"] / len(values["problems"]), 4),
            **{f"problems_overlap_{name}": len(values["problems"] & problems) for name, problems in releases.items()},
        }
    return {
        "partitions": partitions,
        "untyped_rows": untyped_rows,
        "unique_problems": len(all_problems),
        **{f"problems_overlap_{name}": len(all_problems & problems) for name, problems in releases.items()},
        **{f"unique_problems_{name}": len(problems) for name, problems in releases.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tokens", "problems"))
    parser.add_argument("--source", required=True, help="registered source prefix, e.g. nemotron_sft_v3/math_proofs_v3")
    parser.add_argument("--tokenizer-manifest", help="pinned SFT tokenizer manifest; required by tokens")
    parser.add_argument("--compare", action="append", default=[], help="dataset@revision with a top-level problem field")
    parser.add_argument("--partition", action="append", default=[], help="data type name; default every partition")
    parser.add_argument("--report-uri", required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("MEASURE_THREADS", "16")))
    args = parser.parse_args()
    if args.command == "tokens" and not args.tokenizer_manifest:
        parser.error("tokens needs --tokenizer-manifest")
    report = measure_tokens(args) if args.command == "tokens" else measure_problems(args)
    payload = json.dumps(report, indent=2, sort_keys=True)
    print(payload, flush=True)
    StoragePath(args.report_uri).write_text(payload + "\n")


if __name__ == "__main__":
    main()
