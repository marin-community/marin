# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure a registered row-partitioned SFT source: token lengths, problems, and release overlap.

The source is a Nemotron math-proofs export: rows carry ``metadata.data_type`` and
``metadata.problem``, and comparison releases carry a top-level ``problem``. ``training`` reports
the exact sequence lengths the SFT filter wrote, after decontamination and deduplication;
``problems`` streams the pinned raw download and each comparison release. Run in region, beside the
bucket that holds the artifacts.
"""

import argparse
import hashlib
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import msgspec
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.datakit.sft_registration import (
    ARTIFACT_LOAD_CONTEXT_KEY,
    PreparedSftData,
    SftFileManifest,
    read_pinned,
)
from marin.datakit.sft_sources import all_sft_sources
from marin.execution.artifact import read_record
from marin.execution.step_status import StatusFile
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.readers import open_file

TOKEN_LIMITS = (131_072, 262_144)


@dataclass
class TypeProblems:
    """Row and distinct-problem counts of one ``data_type`` in the pinned download."""

    rows: int = 0
    problems: set[str] = field(default_factory=set)


def problem_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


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


def partitions_of(source: str) -> list[str]:
    return sorted(name for name in all_sft_sources() if name == source or name.startswith(f"{source}/"))


def v3_problem_sets(download_root: str, workers: int) -> dict[str, TypeProblems]:
    files = data_files(download_root, ".jsonl")
    decoder = msgspec.json.Decoder()
    skipped: list[int] = []

    def read_file(path):
        local: dict[str, TypeProblems] = {}
        with open_file(str(path), "rt") as stream:
            for line_number, line in enumerate(stream, start=1):
                record = decoder.decode(line)
                metadata = record.get("metadata")
                if not isinstance(metadata, dict) or not metadata.get("data_type") or not metadata.get("problem"):
                    print(f"skipping untyped row {path}:{line_number}", flush=True)
                    skipped.append(line_number)
                    continue
                counts = local.setdefault(metadata["data_type"], TypeProblems())
                counts.rows += 1
                counts.problems.add(problem_digest(metadata["problem"]))
        return local

    combined: dict[str, TypeProblems] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local in pool.map(read_file, files):
            for data_type, values in local.items():
                counts = combined.setdefault(data_type, TypeProblems())
                counts.rows += values.rows
                counts.problems |= values.problems
    combined["untyped"] = TypeProblems(rows=len(skipped))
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


def training_files(source: str) -> list[StoragePath]:
    """The prepared training files of one registry source, from its newest filter-step record."""
    pattern = prefix_join(prefix_join(marin_prefix(), "datakit/sft-filter"), f"{source}_*")
    candidates = sorted(StoragePath(pattern).glob(), key=str)
    built = [path for path in candidates if StatusFile(str(path), worker_id="sft-measurement").status == STATUS_SUCCESS]
    if not built:
        raise FileNotFoundError(f"no prepared training step for {source}")
    record = read_record(str(built[-1]))
    if record is None or record.result is None:
        raise ValueError(f"prepared training step for {source} has no record")
    prepared = PreparedSftData.model_validate(record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    manifest = SftFileManifest.model_validate_json(read_pinned(prepared.output_manifest))
    return [StoragePath(reference.uri) for reference in manifest.files]


def measure_training(args) -> dict:
    report: dict = {"token_limits": list(TOKEN_LIMITS), "partitions": {}}
    for name in partitions_of(args.source):
        if args.partition and name.rsplit("/", 1)[-1] not in args.partition:
            continue
        lengths: list[int] = []
        supervised = 0
        for path in training_files(name):
            with path.open("rb") as stream:
                for batch in pq.ParquetFile(stream).iter_batches(
                    batch_size=64, columns=["input_ids", "assistant_masks"]
                ):
                    for ids, mask in zip(
                        batch.column("input_ids").to_pylist(), batch.column("assistant_masks").to_pylist(), strict=True
                    ):
                        lengths.append(len(ids))
                        supervised += sum(mask)
        lengths.sort()
        report["partitions"][name] = {
            "rows": len(lengths),
            "tokens_total": sum(lengths),
            "supervised_tokens_total": supervised,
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


def measure_problems(args) -> dict:
    sources = all_sft_sources()
    per_type = v3_problem_sets(sources[partitions_of(args.source)[0]].chat_steps[0].output_path, args.workers)
    releases = {release.rsplit("@", 1)[0]: release_problems(release) for release in args.compare}
    untyped_rows = per_type.pop("untyped", TypeProblems()).rows
    all_problems: set[str] = set()
    partitions: dict = {}
    for data_type, values in per_type.items():
        all_problems |= values.problems
        partitions[f"{args.source}/{data_type}"] = {
            "raw_rows": values.rows,
            "unique_problems": len(values.problems),
            "rows_per_problem": round(values.rows / len(values.problems), 4),
            **{f"problems_overlap_{name}": len(values.problems & problems) for name, problems in releases.items()},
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
    parser.add_argument("command", choices=("training", "problems"))
    parser.add_argument("--source", required=True, help="registered source prefix, e.g. nemotron_sft_v3/math_proofs_v3")
    parser.add_argument("--compare", action="append", default=[], help="dataset@revision with a top-level problem field")
    parser.add_argument("--partition", action="append", default=[], help="data type name; default every partition")
    parser.add_argument("--report-uri", required=True)
    parser.add_argument("--workers", type=int, default=16, help="threads for the raw-shard pass")
    args = parser.parse_args()
    report = measure_training(args) if args.command == "training" else measure_problems(args)
    payload = json.dumps(report, indent=2, sort_keys=True)
    print(payload, flush=True)
    StoragePath(args.report_uri).write_text(payload + "\n")


if __name__ == "__main__":
    main()
