# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run regional post-hoc behavior grading with resumable S3 judgment shards."""

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from iris.client.client import iris_ctx
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import secret_path
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.loop_rubric_judge.archive_signals import (
    ArchivedVerdict,
    archived_verdicts,
    matching_verdict,
)
from experiments.post_training.loop_rubric_judge.judge import (
    BASE_RUBRIC_SHA256,
    MODEL,
    MODEL_REVISION,
    Scope,
    judge_spec,
    judge_trace,
    run_split,
)
from experiments.post_training.loop_rubric_judge.sources import (
    NativeCoverage,
    NativeRun,
    native_episodes,
    native_runs,
    retained_record,
)
from experiments.post_training.loop_rubric_judge.trace_input import Decoder, TraceInput, native_trace, retained_trace
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI

SHARED_SERIES_RUN_PREFIXES = (
    "mochi-combined-105-115-",
    "mochi-loop-judge-control-805ebafc4e-",
    "mochi-loop-judge-control-a7c6509b9a-",
)


@dataclass(frozen=True)
class TraceIdentity:
    series: str
    run: str
    arm: str
    rollout_id: str
    attempt_id: str

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ScoringInput:
    identity: TraceIdentity
    trace: TraceInput
    source: dict[str, Any]
    archived: ArchivedVerdict | None


def endpoint_connection(endpoint: str) -> JudgeConnection:
    """Resolve the judge's trusted in-cluster endpoint from an Iris scoring task."""
    address = iris_ctx().client.resolve_endpoint(endpoint)
    return JudgeConnection(address.rstrip("/") + "/v1", "in-cluster")


def score_input(item: ScoringInput, connection: JudgeConnection, tokenizer: PreTrainedTokenizerBase) -> dict:
    scope = Scope.SUPPLEMENT if item.archived else Scope.FULL
    spec = judge_spec(scope)
    prompt = spec.system_prompt + spec.prompt_template.format(reference=spec.references[0], candidate=item.trace.text)
    input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False)) + 64
    judgment = judge_trace(
        item.trace.text,
        generated_tokens=item.trace.generated_tokens,
        input_tokens=input_tokens,
        input_complete=item.trace.complete,
        connection=connection,
        archived=item.archived.categories if item.archived else None,
    )
    # Evidence is addressed in the original trace; no task text, identities, or raw replies are republished.
    categories = {
        name: {
            "flag": category.flag,
            "confidence": category.confidence,
            "source": category.source,
            "evidence_sha256": (
                hashlib.sha256(category.evidence_span.encode()).hexdigest() if category.evidence_span else None
            ),
            "evidence_start": item.trace.text.find(category.evidence_span) if category.evidence_span else None,
        }
        for name, category in judgment.categories.items()
    }
    return {
        "schema_version": 1,
        "judge_model": MODEL,
        "judge_model_revision": MODEL_REVISION,
        "series_memberships": (
            ["105", "115"] if item.identity.run.startswith(SHARED_SERIES_RUN_PREFIXES) else [item.identity.series]
        ),
        "key": item.identity.key,
        **asdict(item.identity),
        "split": run_split(item.identity.run),
        "source": item.source,
        "input_sha256": item.trace.sha256,
        "decoder_revision": MOCHI_TOKENIZER_REVISION,
        "renderer_sha256": hashlib.sha256(Path(__file__).with_name("trace_input.py").read_bytes()).hexdigest(),
        "input_complete": item.trace.complete,
        "generated_tokens": item.trace.generated_tokens,
        "judge_input_tokens": input_tokens,
        "reward": judgment.reward,
        "categories": categories,
        "error": judgment.error,
        "archived_105_source": item.archived.source if item.archived else None,
        "base_rubric_sha256": BASE_RUBRIC_SHA256,
        "rubric_sha256": hashlib.sha256(spec.references[0].encode()).hexdigest(),
    }


def native_inputs(
    run: NativeRun, decoder: Decoder, archive, limit: int, counts: NativeCoverage
) -> Iterator[ScoringInput]:
    count = 0
    for attempt, conversations, commit in native_episodes(run, counts):
        counts.rollouts_with_conversations += 1
        trace = native_trace(conversations, decoder, stop_reason=attempt["stop_reason"])
        if trace.generated_tokens == 0:
            continue
        counts.generated_rollouts += 1
        identity = TraceIdentity(
            run.series,
            run.run,
            "control" if "control-" in run.run else "treatment",
            attempt["rollout_id"],
            attempt["attempt_id"],
        )
        key = identity.key
        if not limit and int(key[:16], 16) % 10 >= 8:
            continue
        yield ScoringInput(
            identity,
            trace,
            {
                "kind": "native",
                "records_uri": run.records_uri,
                "commit": commit,
                "conversation_indices": [row["conversation_index"] for row in conversations],
                "hf_revision": run.hf_revision,
                "hf_manifest": run.hf_manifest,
            },
            matching_verdict(archive, run.run, attempt, trace),
        )
        count += 1
        if limit and count >= limit:
            return


def retained_inputs(run: dict, decoder: Decoder, limit: int) -> Iterator[ScoringInput]:
    fs, key = filesystem_for(run["plan"])
    entries = []
    with fs.open(key, "rb") as source, gzip.GzipFile(fileobj=source) as zipped:
        for line in zipped:
            entry = json.loads(line)
            if limit or entry["selected"]:
                entries.append(entry)
            if limit and len(entries) >= limit:
                break
    with ThreadPoolExecutor(max_workers=8) as readers:
        for batch in batched(entries, 64):
            records = readers.map(lambda entry: retained_record(entry["uri"], entry["member"]), batch)
            for entry, record in zip(batch, records, strict=True):
                if record["record_id"] != entry["record_id"]:
                    raise ValueError("frozen trace pointer names a different record")
                trace = retained_trace(record, decoder)
                identity = TraceIdentity(
                    "91", run["run"], run["run"].split("/")[0], record["record_id"], record["run_id"]
                )
                yield ScoringInput(
                    identity,
                    trace,
                    {
                        "kind": "retained-v7",
                        "uri": entry["uri"],
                        "member": entry["member"],
                        "record_id": record["record_id"],
                    },
                    None,
                )


def score_run(inputs, output: str, connections: list[JudgeConnection], tokenizer, concurrency: int) -> dict:
    fs, base = filesystem_for(output)
    totals = Counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for index, batch in enumerate(batched(inputs, 100)):
            key = f"{base}/part-{index:06d}.jsonl.gz"
            if fs.exists(key):
                rows = [json.loads(line) for line in gzip.decompress(fs.cat(key)).splitlines()]
                if [(row["key"], row["input_sha256"]) for row in rows] != [
                    (item.identity.key, item.trace.sha256) for item in batch
                ]:
                    raise ValueError("resume shard does not match the frozen source input")
            else:
                rows = list(
                    pool.map(
                        lambda item: score_input(
                            item, connections[int(item.identity.key[:16], 16) % len(connections)], tokenizer
                        ),
                        batch,
                    )
                )
                content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()
                fs.pipe(key, gzip.compress(content, mtime=0))
            totals["attempted"] += len(rows)
            totals["scored"] += sum(row["reward"] is not None for row in rows)
            totals["negative"] += sum(row["reward"] is not None and row["reward"] < 0 for row in rows)
            totals["archived_105"] += sum(row["archived_105_source"] is not None for row in rows)
            print(json.dumps({"output": output, "part": index, **totals}), flush=True)
    fs.pipe(f"{base}/summary.json", json.dumps(dict(totals)).encode())
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("native", "retained"), required=True)
    parser.add_argument("--endpoint", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--smoke-per-run", type=int, default=0)
    parser.add_argument("--run-contains", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    decoder = AutoTokenizer.from_pretrained(MOCHI_TOKENIZER_URI, revision=MOCHI_TOKENIZER_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    connections = [endpoint_connection(endpoint) for endpoint in args.endpoint]
    if args.source == "native":
        values = dotenv_values(secret_path("SOURCE_ENV"), interpolate=False)
        token = values.get("HF_READ_TOKEN") or values["HF_WRITE_TOKEN"]
        archive = archived_verdicts(token)
        for run in native_runs(token):
            if args.run_contains not in run.run:
                continue
            output = f"{args.output}/{run.series}/{run.run}"
            counts = NativeCoverage()
            result = score_run(
                native_inputs(run, decoder, archive, args.smoke_per_run, counts),
                output,
                connections,
                tokenizer,
                args.concurrency,
            )
            result.update(asdict(counts))
            fs, key = filesystem_for(output + "/coverage.json")
            fs.pipe(
                key,
                json.dumps(
                    {"run": asdict(run), "results": result, "coverage_complete": args.smoke_per_run == 0}
                ).encode(),
            )
            print(json.dumps({"run": asdict(run), "results": result}), flush=True)
    else:
        fs, key = filesystem_for("s3://marin-us-east-08a/marin/users/benfeuer/loop-rubric-judge/inventory/all91-80.json")
        for run in json.loads(fs.cat(key)):
            if args.run_contains not in run["run"]:
                continue
            output = f"{args.output}/91/{run['run']}"
            result = score_run(
                retained_inputs(run, decoder, args.smoke_per_run), output, connections, tokenizer, args.concurrency
            )
            fs, key = filesystem_for(output + "/coverage.json")
            fs.pipe(
                key,
                json.dumps({"run": run, "results": result, "coverage_complete": args.smoke_per_run == 0}).encode(),
            )
            print(json.dumps({"run": run, "results": result}), flush=True)


if __name__ == "__main__":
    main()
