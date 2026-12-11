# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze validated completed judgments and prepare exact-input reward training data."""

import argparse
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import batched

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer

from experiments.post_training.loop_rubric_judge.judge import (
    ADDED_CATEGORIES,
    BASE_CATEGORIES,
    BASE_RUBRIC_SHA256,
    MAX_INPUT_TOKENS,
    MODEL,
    MODEL_REVISION,
    Category,
    SignalSource,
    behavior_reward,
    run_split,
)
from experiments.post_training.loop_rubric_judge.score import (
    SHARED_SERIES_RUN_PREFIXES,
    TraceIdentity,
    native_inputs,
    retained_inputs,
)
from experiments.post_training.loop_rubric_judge.sources import NativeCoverage, NativeRun
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI

TOKEN_SCHEMA = pa.schema(
    [
        ("input_ids", pa.list_(pa.int32())),
        ("label", pa.float32()),
        ("key", pa.string()),
        ("run", pa.string()),
        ("series_memberships", pa.list_(pa.string())),
        ("generated_tokens", pa.int32()),
        ("input_tokens", pa.int32()),
        ("input_sha256", pa.string()),
        ("flags", pa.list_(pa.string())),
    ]
)


@dataclass(frozen=True)
class JudgmentShard:
    uri: str
    sha256: str


@dataclass(frozen=True)
class FrozenRun:
    series: str
    name: str
    coverage: dict
    shards: list[JudgmentShard]


def validated_reward(row: dict) -> bool:
    """Validate the persisted grading contract, returning whether a score exists."""
    identity = TraceIdentity(**{field: row[field] for field in ("series", "run", "arm", "rollout_id", "attempt_id")})
    assert row["key"] == identity.key and row["split"] == run_split(row["run"])
    assert row["schema_version"] == 1 and len(row["input_sha256"]) == 64
    assert row["judge_model"] == MODEL and row["judge_model_revision"] == MODEL_REVISION
    assert row["base_rubric_sha256"] == BASE_RUBRIC_SHA256
    assert row["decoder_revision"] == MOCHI_TOKENIZER_REVISION
    if row["reward"] is None:
        assert row["error"]
        return False
    assert row["input_complete"] and row["error"] is None and row["judge_input_tokens"] <= MAX_INPUT_TOKENS
    assert type(row["generated_tokens"]) is int and row["generated_tokens"] > 0
    assert set(row["categories"]) == set(BASE_CATEGORIES + ADDED_CATEGORIES)
    categories = {}
    for name, category in row["categories"].items():
        assert type(category["flag"]) is bool
        assert math.isfinite(category["confidence"]) and 0 <= category["confidence"] <= 1
        source = SignalSource(category["source"])
        expected = (
            SignalSource.ARCHIVED_105
            if row["archived_105_source"] and name in BASE_CATEGORIES
            else SignalSource.NEW_JUDGE
        )
        assert source == expected
        categories[name] = Category(category["flag"], category["confidence"], "", source)
    assert math.isclose(row["reward"], behavior_reward(categories, row["generated_tokens"]), rel_tol=0, abs_tol=1e-12)
    return True


def freeze_completed(source: str, output: str, model_manifest: str, max_tokens: int) -> None:
    """Audit every selected row in completed runs and publish an immutable manifest."""
    fs, base = filesystem_for(source)
    keys = sorted(fs.find(base))
    runs = []
    seen = set()
    counts = Counter()
    source_run_splits: dict[str, set[str]] = {}
    for key in keys:
        if not key.endswith("/coverage.json"):
            continue
        coverage = json.loads(fs.cat(key))
        if not coverage["coverage_complete"]:
            continue
        relative = key.removeprefix(base + "/")
        series = relative.split("/", 1)[0]
        name = coverage["run"]["run"]
        prefix = key.removesuffix("coverage.json")
        shards = []
        actual = Counter()
        for part in (entry for entry in keys if entry.startswith(prefix + "part-") and entry.endswith(".jsonl.gz")):
            data = fs.cat(part)
            shards.append(
                JudgmentShard(source.rstrip("/") + "/" + part.removeprefix(base + "/"), hashlib.sha256(data).hexdigest())
            )
            for line in gzip.decompress(data).splitlines():
                row = json.loads(line)
                assert row["run"] == name and row["series"] == series and row["key"] not in seen
                seen.add(row["key"])
                scored = validated_reward(row)
                if series != "91":
                    assert row["source"]["commit"] == coverage["run"]["source_commit"]
                    assert row["source"]["records_uri"] == coverage["run"]["records_uri"]
                else:
                    source_run_splits.setdefault(row["attempt_id"], set()).add(row["split"])
                actual["attempted"] += 1
                actual["scored"] += scored
                actual["negative"] += scored and row["reward"] < 0
                actual["archived_105"] += row["archived_105_source"] is not None
        assert all(
            coverage["results"].get(field, 0) == actual[field]
            for field in ("attempted", "scored", "negative", "archived_105")
        )
        counts.update(actual)
        runs.append(FrozenRun(series, name, coverage, shards))
    assert all(len(splits) == 1 for splits in source_run_splits.values())
    model_fs, model_key = filesystem_for(model_manifest)
    model = json.loads(model_fs.cat(model_key))
    manifest = {
        "source": source,
        "model": model,
        "max_tokens": max_tokens,
        "selection": "completed runs, scored complete inputs only; full inputs over max_tokens excluded",
        "counts": dict(counts),
        "runs": [asdict(run) for run in runs],
    }
    destination, path = filesystem_for(output)
    destination.pipe_file(path, json.dumps(manifest, allow_nan=False).encode(), mode="create")
    print(json.dumps({"manifest": output, "completed_runs": len(runs), **counts}), flush=True)


def prepare_partition(manifest_uri: str, output: str, series: str, partition: int, partitions: int) -> None:
    """Reconstruct full judged inputs once per run and stream token shards to regional storage."""
    manifest_fs, manifest_key = filesystem_for(manifest_uri)
    raw = manifest_fs.cat(manifest_key)
    manifest = json.loads(raw)
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["model"]["model"], revision=manifest["model"]["revision"], token=False
    )
    decoder = AutoTokenizer.from_pretrained(MOCHI_TOKENIZER_URI, revision=MOCHI_TOKENIZER_REVISION)
    fs, base = filesystem_for(output)
    for frozen in manifest["runs"]:
        if (
            frozen["series"] != series
            or int(hashlib.sha256(frozen["name"].encode()).hexdigest()[:16], 16) % partitions != partition
        ):
            continue
        prefix = base + "/" + series + "/" + frozen["name"]
        receipt_key = prefix + "/PREPARED.json"
        if fs.exists(receipt_key):
            assert json.loads(fs.cat(receipt_key))["manifest_sha256"] == manifest_sha256
            continue
        judged = {}
        for shard in frozen["shards"]:
            sf, sk = filesystem_for(shard["uri"])
            content = sf.cat(sk)
            assert hashlib.sha256(content).hexdigest() == shard["sha256"]
            for line in gzip.decompress(content).splitlines():
                row = json.loads(line)
                if validated_reward(row):
                    judged[row["key"]] = row
        counts = Counter()
        files = []
        matched = set()
        coverage = frozen["coverage"]
        inputs = (
            retained_inputs(coverage["run"], decoder, 0)
            if series == "91"
            else native_inputs(NativeRun(**coverage["run"]), decoder, {}, 0, NativeCoverage())
        )
        for batch in batched(inputs, 100):
            records = []
            for item in batch:
                key = item.identity.key
                if key not in judged:
                    continue
                row = judged[key]
                assert key not in matched and item.trace.complete
                assert (
                    item.trace.sha256 == row["input_sha256"] and item.trace.generated_tokens == row["generated_tokens"]
                )
                matched.add(key)
                ids = tokenizer.encode(item.trace.text, add_special_tokens=True, truncation=False)
                counts["scored_inputs_reconstructed"] += 1
                if len(ids) > manifest["max_tokens"]:
                    counts["excluded_long"] += 1
                    counts["excluded_long_negative"] += row["reward"] < 0
                    continue
                counts["eligible"] += 1
                counts["eligible_negative"] += row["reward"] < 0
                records.append(
                    {
                        "input_ids": ids,
                        "label": row["reward"],
                        "key": key,
                        "run": row["run"],
                        "series_memberships": row["series_memberships"],
                        "generated_tokens": row["generated_tokens"],
                        "input_tokens": len(ids),
                        "input_sha256": row["input_sha256"],
                        "flags": [name for name, category in row["categories"].items() if category["flag"]],
                    }
                )
            if not records:
                continue
            buffer = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(records, schema=TOKEN_SCHEMA), buffer, compression="zstd")
            data = buffer.getvalue()
            key = prefix + f"/part-{len(files):06d}.parquet"
            if fs.exists(key):
                assert fs.cat(key) == data
            else:
                fs.pipe_file(key, data, mode="create")
            files.append(
                {
                    "uri": output.rstrip("/") + "/" + key.removeprefix(base + "/"),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "rows": len(records),
                }
            )
            print(json.dumps({"run": frozen["name"], **counts}), flush=True)
        assert matched == set(judged)
        receipt = {
            "manifest_sha256": manifest_sha256,
            "run": frozen["name"],
            "series": series,
            "split": run_split(frozen["name"]),
            "counts": dict(counts),
            "files": files,
        }
        fs.pipe_file(receipt_key, json.dumps(receipt, allow_nan=False).encode(), mode="create")
        print(json.dumps({"prepared": frozen["name"], **counts}), flush=True)


def training_catalog(manifest_uri: str, tokenized: str, output: str, selection: str) -> None:
    """Freeze prepared whole runs for an initial fit or a complete-data refresh."""
    fs, key = filesystem_for(manifest_uri)
    raw = fs.cat(key)
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    selected = []
    pending = []
    counts = Counter()
    validation_series = Counter()
    split_counts = Counter()
    for run in manifest["runs"]:
        rf, rk = filesystem_for(tokenized.rstrip("/") + "/" + run["series"] + "/" + run["name"] + "/PREPARED.json")
        if not rf.exists(rk):
            pending.append(run["name"])
            continue
        prepared = json.loads(rf.cat(rk))
        assert prepared["manifest_sha256"] == digest and prepared["run"] == run["name"]
        assert prepared["split"] == run_split(run["name"])
        reconstructed = prepared["counts"].get("scored_inputs_reconstructed", 0)
        eligible = prepared["counts"].get("eligible", 0)
        assert reconstructed == run["coverage"]["results"].get("scored", 0)
        assert eligible + prepared["counts"].get("excluded_long", 0) == reconstructed
        assert sum(file["rows"] for file in prepared["files"]) == eligible
        memberships = ("105", "115") if run["name"].startswith(SHARED_SERIES_RUN_PREFIXES) else (run["series"],)
        if prepared["split"] == "validation":
            validation_series.update({name: eligible for name in memberships})
        split_counts[prepared["split"]] += eligible
        counts.update(prepared["counts"])
        selected.append({**run, "preparation": prepared})
    if selection == "complete" and pending:
        raise ValueError(f"{len(pending)} runs are still being prepared")
    assert all(validation_series[name] > 0 for name in ("105", "115", "91"))
    assert split_counts["train"] > 0 and split_counts["validation"] > 0
    catalog = {
        "preparation_manifest": manifest_uri,
        "preparation_manifest_sha256": digest,
        "model": manifest["model"],
        "max_tokens": manifest["max_tokens"],
        "selection": selection,
        "runs": selected,
        "unprepared_runs": pending,
        "counts": dict(counts),
        "split_counts": dict(split_counts),
        "validation_series": dict(validation_series),
    }
    target, path = filesystem_for(output)
    target.pipe_file(path, json.dumps(catalog, allow_nan=False).encode(), mode="create")
    print(
        json.dumps(
            {"catalog": output, "runs": len(selected), "pending": len(pending), "split_counts": dict(split_counts)}
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    freeze = subcommands.add_parser("freeze")
    freeze.add_argument("--source", required=True)
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--model-manifest", required=True)
    freeze.add_argument("--max-tokens", type=int, required=True)
    prepare = subcommands.add_parser("prepare")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--series", choices=("105", "115", "91"), required=True)
    prepare.add_argument("--partition", type=int, required=True)
    prepare.add_argument("--partitions", type=int, required=True)
    catalog = subcommands.add_parser("catalog")
    catalog.add_argument("--manifest", required=True)
    catalog.add_argument("--tokenized", required=True)
    catalog.add_argument("--output", required=True)
    catalog.add_argument("--selection", choices=("ready", "complete"), required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_completed(args.source, args.output, args.model_manifest, args.max_tokens)
        return
    if args.command == "catalog":
        training_catalog(args.manifest, args.tokenized, args.output, args.selection)
        return
    prepare_partition(args.manifest, args.output, args.series, args.partition, args.partitions)


if __name__ == "__main__":
    main()
