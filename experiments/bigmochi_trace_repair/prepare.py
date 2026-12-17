# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the trace-repair inputs from the Big Mochi inspection exports inside a us-east-02a job.

Stages, run in this order with one job submission:

``--upload``   publish the small inspection exports bundled with this job to object storage.
``--pool``     rebuild the repair pool parquet from the published attempts table.
``--tasks``    select the 964 Hard Tasks from the training task-selection parquet and publish a
               compact task summary plus the full task specs used later for grading.
``--extract``  read each pool attempt's rollout record and publish its conversations with token IDs.

Everything lands under ``s3://marin-us-east-02a/marin/users/benfeuer/bigmochi-trace-repair``; the
trace-repair pipeline reads it from in-region jobs.
"""

import argparse
import base64
import csv
import gzip
import io
import json
import logging
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.rl.rollouts import read_rollout
from huggingface_hub import hf_hub_download
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from tokenizers import Tokenizer

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

BASE = "s3://marin-us-east-02a/marin/users/benfeuer/bigmochi-trace-repair"
INPUTS = f"{BASE}/inputs"
POOL = f"{BASE}/pool.parquet"
TASKS = f"{BASE}/tasks.jsonl.gz"
SPECS = f"{BASE}/specs.jsonl.gz"
EXTRACT = f"{BASE}/extract"
COMPACT = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/compact"
TOKENIZER_DIR = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/tokenizer"
TOKENIZER = f"{TOKENIZER_DIR}/tokenizer.json"
MOCHI_REPO = "marin-community/marin-tokenizer-tools"
MOCHI_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
ATTEMPTS = f"{INPUTS}/all_train_attempts.parquet"
SOLVED_UNDER_HALF = f"{INPUTS}/solved_under_half.parquet"
NEVER_SOLVED = f"{INPUTS}/hublot_tasks.csv"
VERDICTS = f"{INPUTS}/all_verdicts.csv"
REFERENCE_GRADES = f"{INPUTS}/reference_grades.json"
REFERENCES = f"{BASE}/references.jsonl.gz"
RELEASE_SPECS = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/specs-release.jsonl.gz"
SELECTIONS = (
    "s3://marin-us-east-02a/marin/rl-data/task-selection/big-mochi/2026.12.14.14583276/train.parquet",
    "s3://marin-us-east-02a/marin/rl-data/task-selection/big-mochi-structural/2026.12.15.4359478/train.parquet",
)
ARCHIVE_BASE = "s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl"
ARCHIVE_DATE = "2026.11.25/exports/run-records"
INPUT_FILES = (
    ("all_train_attempts.parquet", "all_train_attempts.parquet"),
    ("solved_under_half.parquet", "solved_under_half.parquet"),
    ("hublot_tasks.csv.txt", "hublot_tasks.csv"),
    ("all_verdicts.csv.txt", "all_verdicts.csv"),
    ("reference_grades.json", "reference_grades.json"),
    ("calibforge_release_specs.jsonl.gz", "calibforge_release_specs.jsonl.gz"),
)
BUNDLE_INPUTS = Path(__file__).with_name("inputs")
INFRA_OUTCOMES = frozenset({"unavailable", "infra_error"})
INFRA_ERROR_TYPES = frozenset(
    {
        "TaskMachineError",
        "VerifierRuntimeError",
        "VerifierTimeoutError",
        "DaytonaOutputUnavailable",
        "EnvironmentStartTimeoutError",
        "MachineDiskFull",
        "ConnectionError",
        "OSError",
    }
)
BLOCK_SHARES = {
    "calibforge": 366,
    "polaris": 168,
    "reasoning_gym": 126,
    "ifeval": 123,
    "stem_mcqa_rima": 92,
    "swe_rebench": 65,
    "if_calendar": 31,
    "taskforge": 28,
    "structural": 1,
}
FAMILIES = (
    "calibforge",
    "polaris",
    "reasoning_gym",
    "ifeval",
    "stem_mcqa_rima",
    "swe_rebench",
    "if_calendar",
    "taskforge",
    "structural",
)


def read_table(
    url: str, *, columns: list[str] | None = None, filters: list[tuple[str, str, object]] | None = None
) -> pa.Table:
    filesystem, path = url_to_fs(url)
    return pq.read_table(path, filesystem=filesystem, columns=columns, filters=filters)


def write_table(table: pa.Table, url: str) -> None:
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer)
    StoragePath(url).write_bytes(buffer.getvalue().to_pybytes())


def upload_inputs() -> None:
    for bundled, published in INPUT_FILES:
        source = BUNDLE_INPUTS / bundled
        if not source.exists():
            continue
        target = f"{INPUTS}/{published}"
        StoragePath(target).write_bytes(source.read_bytes())
        logger.info("uploaded %s -> %s", bundled, target)


def archive_uri(run: str) -> str:
    return f"{ARCHIVE_BASE}/{run}/{ARCHIVE_DATE}"


def hard_task_families() -> dict[str, str]:
    """Return ``{task_id: family}`` for the 964 Hard Tasks, from the published exports."""
    tasks: dict[str, str] = {}
    solved = read_table(SOLVED_UNDER_HALF, columns=["task_id", "family"]).to_pylist()
    for row in solved:
        tasks[row["task_id"]] = row["family"]
    with StoragePath(NEVER_SOLVED).open("r") as handle:
        next(handle)
        for line in handle:
            task_id, family = line.split(",", 2)[:2]
            tasks.setdefault(task_id, family)
    return tasks


def build_pool() -> None:
    tasks = hard_task_families()
    logger.info("hard tasks: %d", len(tasks))
    table = read_table(ATTEMPTS)
    task_table = pa.table({"task_id": list(tasks), "pool_family": list(tasks.values())})
    table = table.filter(pc.is_in(table["task_id"], value_set=pa.array(list(tasks))))
    joined = table.join(task_table, "task_id")
    zeros = pc.equal(joined["reward"], 0.0).cast(pa.bool_())
    unsolved = pc.less(joined["reward"], 1.0)
    infra = pc.or_(
        pc.is_in(joined["outcome_status"], value_set=pa.array(sorted(INFRA_OUTCOMES))),
        pc.is_in(joined["error_type"], value_set=pa.array(sorted(INFRA_ERROR_TYPES))),
    )
    pool = joined.filter(pc.and_(unsolved, pc.invert(infra)))
    pool = pool.set_column(pool.column_names.index("family"), "family", pool["pool_family"]).drop_columns(
        ["pool_family"]
    )
    logger.info(
        "attempts=%d in_tasks=%d unsolved=%d zero=%d pool=%d",
        table.num_rows,
        joined.num_rows,
        pc.sum(unsolved).as_py(),
        pc.sum(pc.and_(unsolved, zeros)).as_py(),
        pool.num_rows,
    )
    counts = pool.group_by("family").aggregate([("task_id", "count")])
    logger.info("pool by family: %s", counts.sort_by("task_id_count").to_pylist())
    write_table(pool, POOL)


def task_summary(task: TaskSpec) -> dict[str, object]:
    return {
        "task_id": task.id,
        "answer_type": str(task.answer_type),
        "answer_format": task.answer_format.model_dump(mode="json"),
        "interaction_tools": [tool.name for tool in task.interaction_tools],
        "final_tools": [tool.name for tool in task.final_tools],
        "tool_bindings": sorted(task.tool_bindings),
        "output_paths": list(task.output_paths),
        "grader": task.grader.model_dump(mode="json") if hasattr(task.grader, "model_dump") else str(task.grader),
        "environment": task.environment_requirements.model_dump(mode="json"),
        "messages": [
            {"role": event.role, "content": event.content}
            for event in task.context.events
            if getattr(event, "content", None) is not None
        ],
    }


def build_tasks() -> None:
    wanted = hard_task_families()
    by_uri: dict[str, dict[str, str]] = {}
    for uri in SELECTIONS:
        table = read_table(uri)
        by_uri[uri] = {json.loads(row["task_spec"])["id"]: row["task_spec"] for row in table.to_pylist()}
        logger.info("%s rows=%d matched=%d", uri, table.num_rows, len(set(by_uri[uri]) & set(wanted)))
    pool = read_table(POOL, columns=["task_id", "dataset_uri"])
    preferred: dict[str, str] = {}
    for row in pool.to_pylist():
        preferred.setdefault(row["task_id"], row["dataset_uri"])
    summaries = []
    spec_blobs = []
    for task_id, family in wanted.items():
        uri = preferred.get(task_id)
        raw = by_uri.get(uri, {}).get(task_id) if uri else None
        if raw is None:
            raw = next((table[task_id] for table in by_uri.values() if task_id in table), None)
        if raw is None:
            continue
        spec = TaskSpec.model_validate(json.loads(raw))
        summary = task_summary(spec)
        summary["family"] = family
        summary["source_uri"] = uri
        summaries.append(summary)
        spec_blobs.append(
            {
                "task_id": task_id,
                "family": family,
                "spec_zlib": base64.b64encode(zlib.compress(raw.encode())).decode(),
            }
        )
    logger.info("matched %d of %d hard tasks", len(summaries), len(wanted))
    missing = sorted(set(wanted) - {summary["task_id"] for summary in summaries})
    if missing:
        logger.warning("tasks absent from every selection parquet: %d %s", len(missing), missing[:10])
    StoragePath(TASKS).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in summaries).encode()))
    StoragePath(SPECS).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in spec_blobs).encode()))


def attempt_records(family: str, limit: int | None, offset: int) -> Iterator[dict[str, object]]:
    pool = read_table(POOL, filters=[("family", "=", family)])
    rows = pool.to_pylist()[offset:]
    if limit is not None:
        rows = rows[:limit]
    yield from read_attempt_records(rows)


def read_attempt_records(rows: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Extract the archived conversations for specific pool rows."""
    for row in rows:
        uri = archive_uri(row["run"])
        record = read_rollout(uri, attempt_id=row["attempt_id"], rollout_id=row["rollout_id"])
        if record is None:
            logger.warning("missing rollout %s/%s", row["attempt_id"], row["rollout_id"])
            continue
        conversations = []
        for conversation in record.conversations:
            messages = []
            for entry in conversation.messages:
                message = entry.message
                generation = entry.generation
                messages.append(
                    {
                        "role": message.role if message else None,
                        "content": message.content if message else None,
                        "content_json": message.content_json if message else None,
                        "tool_calls": (
                            [
                                {"id": call.id, "name": call.name, "arguments_json": call.arguments_json}
                                for call in message.tool_calls
                            ]
                            if message is not None and message.tool_calls
                            else None
                        ),
                        "tool_call_id": message.tool_call_id if message else None,
                        "invalid_message_json": entry.invalid_message_json,
                        "generation": (
                            {
                                "prompt_token_ids": generation.prompt_token_ids,
                                "response_token_ids": generation.response_token_ids,
                                "stop_reason": generation.stop_reason,
                                "response_text": generation.response_text,
                                "request_options_json": generation.request_options_json,
                            }
                            if generation is not None
                            else None
                        ),
                    }
                )
            conversations.append({"index": conversation.conversation_index, "messages": messages})
        yield {
            "attempt": {
                key: row[key]
                for key in (
                    "run",
                    "step",
                    "task_id",
                    "family",
                    "group_id",
                    "repetition_index",
                    "retry_index",
                    "reward",
                    "outcome_status",
                    "failure_kind",
                    "error_type",
                    "stop_reason",
                    "finished_at_ms",
                    "rollout_id",
                    "attempt_id",
                )
            },
            "harness": record.attempt.harness,
            "attempt_stop_reason": record.attempt.stop_reason,
            "sampling": record.attempt.sampling_json,
            "grades": [
                {
                    "source": grade.source.value,
                    "status": grade.status.value,
                    "score": grade.score,
                    "reason": grade.reason,
                    "detail": (grade.detail_json or "")[:20000],
                    "diagnostics": (grade.diagnostics_json or "")[:20000],
                }
                for grade in record.attempt.grades
            ],
            "conversations": conversations,
        }


def extract(family: str, limit: int | None, offset: int) -> None:
    target = f"{EXTRACT}/{family}/part-{offset:05d}.jsonl.gz"
    rows = list(attempt_records(family, limit, offset))
    if not rows:
        raise SystemExit(f"no attempts extracted for {family}")
    StoragePath(target).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
    logger.info("wrote %s rows=%d", target, len(rows))


def explore() -> None:
    for uri in SELECTIONS:
        filesystem, path = url_to_fs(uri)
        schema = pq.ParquetFile(filesystem.open(path)).schema_arrow
        logger.info("schema %s: %s", uri, [field.name for field in schema])
    parent = "s3://marin-us-east-02a/marin/rl-data/task-selection"
    for path in sorted(str(child) for child in StoragePath(parent).ls()):
        logger.info("selection: %s", path)
        for grandchild in sorted(str(child) for child in StoragePath(path).ls())[:12]:
            logger.info("  %s", grandchild)
    pool = read_table(POOL)
    by_uri: dict[str, int] = {}
    for row in pool.group_by("dataset_uri").aggregate([("task_id", "count")]).to_pylist():
        by_uri[str(row["dataset_uri"])] = row["task_id_count"]
    for uri, count in sorted(by_uri.items(), key=lambda item: -item[1]):
        logger.info("dataset_uri %5d %s", count, uri)


def publish_tokenizer() -> None:
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = hf_hub_download(MOCHI_REPO, name, revision=MOCHI_REVISION)
        StoragePath(f"{TOKENIZER_DIR}/{name}").write_bytes(Path(path).read_bytes())
        logger.info("published %s bytes=%d", name, Path(path).stat().st_size)


def publish_references() -> None:
    """Publish whether each never-solved task's reference works with its own grader."""
    records = json.loads(StoragePath(REFERENCE_GRADES).read_text())
    rows = []
    for record in records:
        grades = [grade for grade in record.get("reference_grades") or [] if grade.get("status") == "graded"]
        rewards = [grade.get("reward") for grade in grades]
        rows.append(
            {
                "task_id": record["task_id"],
                "family": record.get("family"),
                "reference_count": len(grades),
                "reference_ok": all(reward == 1.0 for reward in rewards) if grades else None,
                "reference_rewards": rewards,
            }
        )
    ok = sum(1 for row in rows if row["reference_ok"])
    logger.info("references: %d tasks, %d with a grading reference", len(rows), ok)
    StoragePath(REFERENCES).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))


def build_block(block: int) -> None:
    """Extract and compact each family's share of a block, offset by the blocks already built."""
    offset = (block - 1) * 1
    for family, share in BLOCK_SHARES.items():
        start = offset * share
        extract(family, share, start)
        compact(family)


def upload_part(name: str) -> None:
    source = BUNDLE_INPUTS / "chunks" / name
    target = f"{INPUTS}/calibforge_release_parts/{name}"
    StoragePath(target).write_bytes(source.read_bytes())
    logger.info("uploaded part %s (%d bytes)", name, source.stat().st_size)


def assemble_parts() -> None:
    names = sorted(path.name for path in StoragePath(f"{INPUTS}/calibforge_release_parts/*.b64.txt").glob())
    encoded = "".join(StoragePath(f"{INPUTS}/calibforge_release_parts/{name}").read_text().strip() for name in names)
    blob = base64.b64decode(encoded)
    StoragePath(f"{INPUTS}/calibforge_release_specs.jsonl.gz").write_bytes(blob)
    logger.info("assembled %d parts bytes=%d", len(names), len(blob))


def publish_release_specs() -> None:
    """Publish the rebuilt calibforge task specs beside the served model, keyed by task id."""
    source = StoragePath(f"{INPUTS}/calibforge_release_specs.jsonl.gz")
    rows = [row for row in jsonl_gz(str(source))]
    logger.info("calibforge rebuilt release specs=%d", len(rows))
    StoragePath(RELEASE_SPECS).write_bytes(
        gzip.compress(
            "\n".join(
                json.dumps(
                    {
                        "task_id": row["task_id"],
                        "spec_zlib": base64.b64encode(zlib.compress(row["task_spec"].encode())).decode(),
                    }
                )
                for row in rows
            ).encode()
        )
    )
    logger.info("published %s", RELEASE_SPECS)


EXTRA_SHARES_2 = {
    "polaris": (300, 700),
    "ifeval": (300, 700),
    "stem_mcqa_rima": (250, 700),
    "if_calendar": (100, 279),
    "taskforge": (100, 252),
    "reasoning_gym": (200, 500),
}
EXTRA_SHARES = {
    "polaris": (168, 300),
    "ifeval": (123, 300),
    "stem_mcqa_rima": (92, 250),
    "if_calendar": (31, 100),
    "taskforge": (28, 100),
    "reasoning_gym": (126, 200),
}


def extend_families(shares: dict[str, tuple[int, int]] | None = None) -> None:
    """Extract and compact further traces beyond each family's block share."""
    for family, (start, stop) in (shares or EXTRA_SHARES).items():
        offset = start
        while offset < stop:
            limit = min(25, stop - offset)
            extract(family, limit, offset)
            compact(family)
            offset += 25


def show_grader(family: str) -> None:
    for row in jsonl_gz(SPECS):
        if row.get("family") != family:
            continue
        spec = json.loads(zlib.decompress(base64.b64decode(row["spec_zlib"])).decode())
        logger.info("task %s", spec["id"])
        logger.info("grader %s", json.dumps(spec["grader"])[:3000])
        logger.info("answer %s", json.dumps(spec["answer_format"])[:600])
        logger.info("resources %s", [item.get("path") for item in spec["resources"]["verifier"]][:12])
        return


def jsonl_gz(url: str) -> Iterator[dict[str, Any]]:
    with StoragePath(url).open("rb") as handle:
        for line in gzip.decompress(handle.read()).decode().splitlines():
            if line.strip():
                yield json.loads(line)


def publish_tables() -> None:
    """Copy the task table and specs beside the served model, so repair jobs read one region."""
    for source in (TASKS, SPECS):
        name = source.rsplit("/", 1)[-1]
        target = f"{COMPACT.rsplit('/', 1)[0]}/{name}"
        StoragePath(target).write_bytes(StoragePath(source).read_bytes())
        logger.info("published %s -> %s", source, target)


def _verdict_index() -> dict[str, dict[str, str]]:
    verdicts: dict[str, dict[str, str]] = {}
    with StoragePath(VERDICTS).open("r") as handle:
        for row in csv.DictReader(io.StringIO(handle.read())):
            task_id = (row.get("task_id") or "").strip()
            if task_id:
                verdicts[task_id] = {key: row.get(key) or "" for key in ("verdict", "cause", "evidence", "action")}
    return verdicts


def compact_attempt(
    raw: dict[str, Any],
    tokenizer: Tokenizer,
    verdicts: dict[str, Any],
    references: dict[str, Any],
    summaries: dict[str, Any],
) -> dict[str, Any]:
    """Decode archived messages while keeping grading and reference metadata separate."""
    task_id = raw["attempt"]["task_id"]
    summary = summaries.get(task_id, {})
    conversation = raw["conversations"][-1] if raw["conversations"] else {"messages": []}
    messages = []
    for entry in conversation["messages"]:
        generation = entry.get("generation") or {}
        response = generation.get("response_token_ids") or []
        served = ""
        thinking = ""
        if entry.get("role") == "assistant" and response:
            served = tokenizer.decode(response, skip_special_tokens=False)
            if common.START_THINK in served:
                body = served.split(common.START_THINK, 1)[1]
                thinking = body.split(common.END_THINK, 1)[0]
        messages.append(
            {
                "role": entry.get("role"),
                "content": entry.get("content"),
                "content_json": entry.get("content_json"),
                "tool_calls": entry.get("tool_calls"),
                "tool_call_id": entry.get("tool_call_id"),
                "served_text": served,
                "thinking": thinking,
                "stop_reason": generation.get("stop_reason"),
                "response_tokens": len(response),
            }
        )
    return {
        "attempt": raw["attempt"],
        "harness": raw.get("harness"),
        "attempt_stop_reason": raw.get("attempt_stop_reason"),
        "checker": raw.get("grades") or [],
        "task": {
            key: summary.get(key)
            for key in (
                "answer_type",
                "answer_format",
                "interaction_tools",
                "final_tools",
                "tool_bindings",
                "output_paths",
                "environment",
                "messages",
                "grader",
            )
        },
        "verdict": verdicts.get(task_id, {}),
        "reference": references.get(task_id, {}),
        "conversation_index": conversation.get("index"),
        "messages": messages,
    }


def compact(family: str) -> None:
    tokenizer = Tokenizer.from_str(StoragePath(TOKENIZER).read_text())
    verdicts = _verdict_index()
    try:
        references = {row["task_id"]: row for row in jsonl_gz(REFERENCES)}
    except FileNotFoundError:
        references = {}
    summaries = {row["task_id"]: row for row in jsonl_gz(TASKS)}
    source = sorted(str(path) for path in StoragePath(f"{EXTRACT}/{family}/*.jsonl.gz").glob())
    for name in source:
        rows: list[dict[str, object]] = []
        with StoragePath(name).open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if not line.strip():
                    continue
                raw = json.loads(line)
                rows.append(compact_attempt(raw, tokenizer, verdicts, references, summaries))
        suffix = name.rsplit("part-", 1)[-1]
        target = f"{COMPACT}/{family}/part-{suffix}"
        StoragePath(target).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
        logger.info("wrote compact %s rows=%d", target, len(rows))


def inspect_compact(family: str, limit: int) -> None:
    names = sorted(str(path) for path in StoragePath(f"{COMPACT}/{family}/*.jsonl.gz").glob())
    for name in names:
        with StoragePath(name).open("rb") as handle:
            rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line]
        for row in rows[:limit]:
            logger.info(
                "attend %s %s",
                name,
                json.dumps(
                    {
                        key: row["attempt"][key]
                        for key in ("task_id", "rollout_id", "reward", "stop_reason", "failure_kind", "error_type")
                    }
                ),
            )
            logger.info("task %s", json.dumps(row["task"])[:1500])
            logger.info("checker %s", json.dumps(row["checker"])[:1200])
            logger.info("grader %s", json.dumps(row["task"].get("grader"))[:1500])
            logger.info("verdict %s", json.dumps(row["verdict"])[:600])
            for index, entry in enumerate(row["messages"]):
                content = entry.get("content") or ""
                served = entry.get("served_text") or ""
                logger.info(
                    "msg %02d role=%s content=%d think_marker=%s served=%d thinking=%d tools=%d stop=%s same_prefix=%s",
                    index,
                    entry.get("role"),
                    len(content),
                    "<|start_think|>" in content,
                    len(served),
                    len(entry.get("thinking") or ""),
                    len(entry.get("tool_calls") or []),
                    entry.get("stop_reason"),
                    served.startswith(content[:200]) if content and served else None,
                )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[prepare] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--tasks", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--tokenizer", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--family-grader", action="store_true")
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--release-specs", action="store_true")
    parser.add_argument("--upload-part", default=None)
    parser.add_argument("--assemble-parts", action="store_true")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--extend2", action="store_true")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.upload:
        upload_inputs()
    if args.pool:
        build_pool()
    if args.tasks:
        build_tasks()
    if args.tokenizer:
        publish_tokenizer()
    if args.publish:
        publish_tables()
    if args.explore:
        explore()
    if args.compact:
        if args.family is None:
            raise SystemExit("--compact needs --family")
        compact(args.family)
    if args.extract:
        if args.family is None:
            raise SystemExit("--extract needs --family")
        extract(args.family, args.limit, args.offset)
    if args.family_grader:
        if args.family is None:
            raise SystemExit("--family-grader needs --family")
        show_grader(args.family)
    if args.upload_part:
        upload_part(args.upload_part)
    if args.assemble_parts:
        assemble_parts()
    if args.release_specs:
        publish_release_specs()
    if args.references:
        publish_references()
    if args.inspect:
        if args.family is None:
            raise SystemExit("--inspect needs --family")
        inspect_compact(args.family, args.limit or 2)
    if args.block:
        build_block(args.block)
    if args.extend:
        extend_families()
    if args.extend2:
        extend_families(EXTRA_SHARES_2)
    if args.sample:
        for family in FAMILIES:
            extract(family, args.sample, 0)
            compact(family)


if __name__ == "__main__":
    main()
