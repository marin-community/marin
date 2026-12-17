# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PrincetonPLI/Goedel-Prover-V3-train Lean 4 proof trajectories as structured Harmony chat.

Each row is one DeepSeek-V4.1-Flash rollout on a Lean 4 theorem: the model reads
``/work/Main.lean``, edits the proof, compiles it, and repairs what the compiler
reports over roughly a hundred turns, with one bash tool. Rows come in two teacher
configurations, ``iter1`` (2,733 rows) and ``iter2`` (4,693 rows); only the train
splits are read.

The source records a per-message ``loss`` of ``all`` on its assistant turns and null
elsewhere, which becomes ``source_train_turns``. Min Li's audit of the pinned revision
removes three things from those rows:

- Four ``iter1`` rows restate miniF2F ``imo_1984_p6``, one of the frozen Lean eval
  problems. Their task key is in :data:`EVAL_OVERLAP_KEYS`, the list
  ``experiments/post_training/task_curation/datasets/lean/goedel_prover_v3_overlap.json``
  records; the whole row is dropped.
- 2,720 rows end with a compression summary: a user request and its trained reply.
  Both are dropped, and so is the tool observation that request answers, because a
  chat record cannot end on an observation. The record then ends on the tool call
  it was answering, and the dropped observation is untrained.
- 6,494 trained assistant turns install network clients, name a benchmark, or recall
  a competition year. Their text stays in context, but they carry ``False`` in
  ``source_train_turns`` so a training mixture can leave them out of the loss.

A row whose text the shared chat guards reject is quarantined with a
``quarantined/<exception>`` counter rather than rewritten; the normalize step fails
above its 5% health limit, so a systematic break surfaces.
"""

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache, partial
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from openai_harmony import Message
from rigging.filesystem.factory import open_url
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from marin.datakit.chat_normalize import (
    CHAT_SCHEMA,
    MAX_REJECTED_RECORD_FRACTION,
    normalize_chat_step,
    validate_chat_messages,
    validate_tool_definitions,
)
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.rollout_transforms import openai_chat_document
from marin.execution.step_spec import StepSpec

REPOSITORY = "PrincetonPLI/Goedel-Prover-V3-train"
REVISION = "2205e193110016515f81a5a799e2526910159add"
ITERATIONS = ("iter1", "iter2")
TRAIN_SPLIT_FILE = "train.parquet"
SOURCE_PREFIX = "goedel-prover-v3"
TRANSFORM_VERSION = "2026.12.17.1"

AUDIT_DATASET_ID = "Min-Li/marin-sft-data-audit"
AUDIT_REVISION = "c9c549de648334b15d3cfe7da09715823f44ac3a"
AUDIT_DIRECTORY = "goedel_prover_v3/pinned_2205e193"
EVAL_OVERLAP_FILE = "eval_overlap.jsonl"
SUMMARY_TURNS_FILE = "summary_turns.jsonl"
ANSWER_SEEKING_TURNS_FILE = "answer_seeking_turns.jsonl"

# Copied from the ``overlapping`` list of the Lean task recipe's eval-overlap scan at
# the pinned revision above. That scan compares every task's statement and informal
# text with miniF2F, ProofNet-Verified, PutnamBench and IMO-LeanProofBench; rerun
# ``experiments/post_training/task_curation/datasets/lean/goedel_overlap.py`` when an
# eval set or the extraction changes and update this set with its output. The audit's
# eval-overlap rows are checked against this set, so lists that disagree fail the
# conversion rather than leaving a held-out problem in the training rows.
EVAL_OVERLAP_KEYS = frozenset({"numina/0b2f6c64-fb4a-5f57-bc8f-ab8b534a5d9f"})

TRAINED_LOSS = "all"
IDENTITY_FIELDS = ("key", "task_id", "run", "copy", "segment")
ROW_GROUP_BATCH_ROWS = 8

SOURCE_CHAT_SCHEMA = pa.schema([*CHAT_SCHEMA, pa.field("source_train_turns", pa.list_(pa.bool_()))])


@dataclass(frozen=True)
class AuditRow:
    """One audited source row: its identity, and what the audit removes from it."""

    key: str
    task_id: str
    run: str
    copy: int
    segment: int
    eval_name: str | None = None
    drop_turns: tuple[int, int] | None = None
    answer_seeking_turns: tuple[int, ...] = ()


@dataclass(frozen=True)
class AuditLists:
    """The audit's per-row decisions for one iteration, keyed by row position."""

    rows: Mapping[int, AuditRow]


def _audit_jsonl(audit_path: str, filename: str) -> Iterator[dict]:
    source = str(StoragePath(audit_path) / AUDIT_DIRECTORY / filename)
    with open_url(source, "rt") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError(f"{source} line {line_number} must be a JSON object")
            yield entry


def _entry_identity(entry: dict, filename: str) -> tuple[int, AuditRow]:
    row = entry.get("row")
    key, task_id, run = entry.get("key"), entry.get("task_id"), entry.get("run")
    copy, segment = entry.get("copy"), entry.get("segment")
    if not isinstance(row, int):
        raise ValueError(f"{filename} entry must carry an integer row position: {entry!r}")
    if not isinstance(key, str) or not isinstance(task_id, str) or not isinstance(run, str):
        raise ValueError(f"{filename} entry must carry string key, task_id, and run: {entry!r}")
    if not isinstance(copy, int) or not isinstance(segment, int):
        raise ValueError(f"{filename} entry must carry integer copy and segment numbers: {entry!r}")
    return row, AuditRow(key=key, task_id=task_id, run=run, copy=copy, segment=segment)


def load_audit_lists(audit_path: str, iteration: str) -> AuditLists:
    """Read the pinned audit rows for one iteration, merging its three files by row position."""
    assembled: dict[int, dict] = {}
    filenames = (EVAL_OVERLAP_FILE, SUMMARY_TURNS_FILE, ANSWER_SEEKING_TURNS_FILE)
    for filename in filenames:
        for entry in _audit_jsonl(audit_path, filename):
            if entry.get("iter") != iteration:
                continue
            row, identity = _entry_identity(entry, filename)
            current = assembled.setdefault(row, {"row": identity, "answer_seeking_turns": []})
            if current["row"] != identity:
                raise ValueError(f"{filename} disagrees with another audit file on {iteration} row {row}")
            if filename == EVAL_OVERLAP_FILE:
                current["eval_name"] = str(entry.get("eval"))
            elif filename == SUMMARY_TURNS_FILE:
                drop_turns = entry.get("drop_turns")
                if not isinstance(drop_turns, list) or len(drop_turns) != 2:
                    raise ValueError(f"{SUMMARY_TURNS_FILE} entry must carry two drop turns: {entry!r}")
                current["drop_turns"] = (int(drop_turns[0]), int(drop_turns[1]))
            else:
                current["answer_seeking_turns"].append(int(entry["turn"]))
    rows = {
        row: AuditRow(
            key=piece["row"].key,
            task_id=piece["row"].task_id,
            run=piece["row"].run,
            copy=piece["row"].copy,
            segment=piece["row"].segment,
            eval_name=piece.get("eval_name"),
            drop_turns=piece.get("drop_turns"),
            answer_seeking_turns=tuple(sorted(piece["answer_seeking_turns"])),
        )
        for row, piece in assembled.items()
    }
    return AuditLists(rows=MappingProxyType(rows))


def _check_audit_identity(row: dict, row_index: int, iteration: str, entry: AuditRow) -> None:
    for name in IDENTITY_FIELDS:
        if row.get(name) != getattr(entry, name):
            raise ValueError(
                f"{iteration} row {row_index} {name} is {row.get(name)!r}, the pinned audit says "
                f"{getattr(entry, name)!r}"
            )
    if entry.eval_name is not None and row["key"] not in EVAL_OVERLAP_KEYS:
        raise ValueError(f"{iteration} row {row_index} is audited as eval overlap but its key is not in the list")


def _drop_summary_turns(messages: list[dict], row_index: int, iteration: str, entry: AuditRow) -> list[dict]:
    """Remove the summary request, its trained reply, and the observation they answer."""
    if entry.drop_turns is None:
        raise ValueError(f"{iteration} row {row_index} has a summary but no audited turn pair")
    request, reply = entry.drop_turns
    if (request, reply) != (len(messages) - 2, len(messages) - 1):
        raise ValueError(f"{iteration} row {row_index} audit drops turns {entry.drop_turns} of {len(messages)}")
    if messages[request].get("role") != "user" or messages[reply].get("role") != "assistant":
        raise ValueError(f"{iteration} row {row_index} audit turns are not a user request and its reply")
    del messages[request:]
    while messages and messages[-1].get("role") == "tool":
        messages.pop()
        counters.pipeline.update_counter(f"{SOURCE_PREFIX}/{iteration}/chat/summary_observation_dropped", 1)
    counters.pipeline.update_counter(f"{SOURCE_PREFIX}/{iteration}/chat/summary_turns_dropped", 1)
    return messages


def _merge_adjacent_user_turns(turns: list[tuple[dict, bool]], *, counter: str) -> list[tuple[dict, bool]]:
    """Join a prompt that follows another user turn, as compaction rows do."""
    merged: list[tuple[dict, bool]] = []
    for message, trained in turns:
        if merged and message.get("role") == "user" and merged[-1][0].get("role") == "user":
            previous, previous_trained = merged[-1]
            joined = f"{previous.get('content') or ''}\n\n{message.get('content') or ''}".strip()
            merged[-1] = ({**previous, "content": joined}, previous_trained and trained)
            counters.pipeline.update_counter(f"{counter}/adjacent_user_merged", 1)
        else:
            merged.append((message, trained))
    return merged


def row_to_chat_doc(row: dict, *, iteration: str, row_index: int, audit: AuditLists) -> list[dict]:
    """Convert one trajectory row to validated Harmony chat, applying the audit's filters."""
    counter = f"{SOURCE_PREFIX}/{iteration}/chat"
    entry = audit.rows.get(row_index)
    if entry is not None:
        _check_audit_identity(row, row_index, iteration, entry)
    has_summary = bool(row.get("summary"))
    if entry is not None and entry.drop_turns is not None and not has_summary:
        raise ValueError(f"{iteration} row {row_index} is audited as a summary row but the row records no summary")
    if row.get("key") in EVAL_OVERLAP_KEYS:
        counters.pipeline.update_counter(f"{counter}/eval_overlap_dropped", 1)
        return []

    messages = list(row.get("messages") or [])
    if has_summary:
        if entry is None:
            raise ValueError(f"{iteration} row {row_index} has a summary but the pinned audit does not list it")
        messages = _drop_summary_turns(messages, row_index, iteration, entry)
    if not messages:
        counters.pipeline.update_counter(f"{counter}/empty_messages_filtered", 1)
        return []

    answer_seeking_turns = set(entry.answer_seeking_turns) if entry is not None else set()
    turns: list[tuple[dict, bool]] = []
    for turn, message in enumerate(messages):
        trained = message.get("loss") == TRAINED_LOSS
        if turn in answer_seeking_turns:
            if message.get("role") != "assistant" or not trained:
                raise ValueError(f"{iteration} row {row_index} turn {turn} is not a trained assistant turn")
            trained = False
            counters.pipeline.update_counter(f"{counter}/answer_seeking_turn_masked", 1)
        turns.append((message, trained))
    turns = _merge_adjacent_user_turns(turns, counter=counter)
    prompt_messages = [message for message, _ in turns]

    tools = list(row.get("tools") or [])
    try:
        document = openai_chat_document(
            prompt_messages,
            REPOSITORY,
            source_id=f"{iteration}/{row['key']}/{row['run']}/{row['copy']}/{row['segment']}",
            chat_template_kwargs={"tools": tools},
            source_train_turns=[trained for _, trained in turns],
        )
        normalized = [Message.from_dict(message) for message in document["messages"]]
        validate_chat_messages(normalized)
        validate_tool_definitions(tools, normalized)
    except (UnicodeError, ValueError) as error:
        counters.pipeline.update_counter(f"{counter}/quarantined/{type(error).__name__}", 1)
        return []
    counters.pipeline.update_counter(f"{counter}/kept", 1)
    return [document]


@dataclass(frozen=True)
class RowGroupTask:
    """One parquet row group and the absolute row index of its first row."""

    path: str
    row_group: int
    start: int
    rows: int


def row_group_tasks(path: str) -> list[RowGroupTask]:
    """Split one parquet file into per-row-group tasks carrying their absolute row offsets."""
    with open_url(path, "rb") as source:
        metadata = pq.ParquetFile(source).metadata
    tasks: list[RowGroupTask] = []
    start = 0
    for group in range(metadata.num_row_groups):
        rows = metadata.row_group(group).num_rows
        tasks.append(RowGroupTask(path=path, row_group=group, start=start, rows=rows))
        start += rows
    return tasks


def _convert_row_group(task: RowGroupTask, *, iteration: str, audit_path: str) -> Iterator[dict]:
    audit = load_audit_lists(audit_path, iteration)
    row_index = task.start
    with open_url(task.path, "rb") as source:
        reader = pq.ParquetFile(source)
        for batch in reader.iter_batches(batch_size=ROW_GROUP_BATCH_ROWS, row_groups=[task.row_group]):
            for row in batch.to_pylist():
                yield from row_to_chat_doc(row, iteration=iteration, row_index=row_index, audit=audit)
                row_index += 1
    expected = task.start + task.rows
    if row_index != expected:
        raise ValueError(f"{task.path} row group {task.row_group} ended at row {row_index}, expected {expected}")


def _guard_rejections(iteration: str, rejected: int, total_rows: int) -> None:
    """Fail when the conversion rejects more rows than the chat health limit allows.

    Rejected rows never reach chat normalization, so its own rejection check cannot
    see them. Intentional evaluation-overlap drops are counted separately.
    """
    if total_rows and rejected / total_rows > MAX_REJECTED_RECORD_FRACTION:
        raise ValueError(
            f"{iteration} conversion rejected {rejected}/{total_rows} rows, above the "
            f"{MAX_REJECTED_RECORD_FRACTION:.0%} health limit"
        )


def transform_chat(input_path: str, audit_path: str, output_path: str, *, iteration: str) -> None:
    """Convert one pinned iteration to chat documents and write parquet under ``output_path``."""
    tasks = row_group_tasks(prefix_join(input_path, f"{iteration}/{TRAIN_SPLIT_FILE}"))
    audit = load_audit_lists(audit_path, iteration)
    total_rows = sum(task.rows for task in tasks)
    if not audit.rows:
        raise ValueError(f"The pinned audit lists no {iteration} rows")
    if max(audit.rows) >= total_rows:
        raise ValueError(f"The pinned audit names {iteration} row {max(audit.rows)} of {total_rows}")
    pipeline = (
        Dataset.from_list(tasks)
        .flat_map(partial(_convert_row_group, iteration=iteration, audit_path=audit_path))
        .write_parquet(
            prefix_join(output_path, "data-{shard:05d}-of-{total:05d}.parquet"),
            schema=SOURCE_CHAT_SCHEMA,
        )
    )
    outcome = ZephyrContext(
        name=f"{SOURCE_PREFIX}-chat-{iteration}", resources=ResourceConfig(cpu=1, ram="32g")
    ).execute(pipeline)
    counter_prefix = f"{SOURCE_PREFIX}/{iteration}/chat"
    rejected = sum(
        count
        for name, count in dict(outcome.counters).items()
        if name.startswith(f"{counter_prefix}/quarantined/") or name == f"{counter_prefix}/empty_messages_filtered"
    )
    _guard_rejections(iteration, rejected, total_rows)


@cache
def audit_step() -> StepSpec:
    """Download the pinned audit row and turn lists."""
    return download_hf_step(
        "raw/marin-sft-data-audit/goedel-prover-v3",
        hf_dataset_id=AUDIT_DATASET_ID,
        revision=AUDIT_REVISION,
        hf_urls_glob=[
            f"{AUDIT_DIRECTORY}/{EVAL_OVERLAP_FILE}",
            f"{AUDIT_DIRECTORY}/{SUMMARY_TURNS_FILE}",
            f"{AUDIT_DIRECTORY}/{ANSWER_SEEKING_TURNS_FILE}",
        ],
    )


@cache
def goedel_prover_v3_chat_normalize_steps() -> dict[str, tuple[StepSpec, ...]]:
    """Return a pinned download, chat transform, and normalization chain per iteration."""
    audit = audit_step()
    steps: dict[str, tuple[StepSpec, ...]] = {}
    for iteration in ITERATIONS:
        download = download_hf_step(
            f"raw/{SOURCE_PREFIX}/{iteration}",
            hf_dataset_id=REPOSITORY,
            revision=REVISION,
            hf_urls_glob=[f"{iteration}/{TRAIN_SPLIT_FILE}"],
        )
        processed = StepSpec(
            name=f"processed-chat/{SOURCE_PREFIX}/{iteration}",
            deps=[download, audit],
            fn=lambda output_path, iteration=iteration, download=download: transform_chat(
                download.output_path, audit.output_path, output_path, iteration=iteration
            ),
            hash_attrs={
                "version": TRANSFORM_VERSION,
                "audit_revision": AUDIT_REVISION,
                "eval_overlap_keys": sorted(EVAL_OVERLAP_KEYS),
                "pinned_revision": REVISION,
            },
        )
        normalized = normalize_chat_step(
            name=f"normalized-chat/{SOURCE_PREFIX}/{iteration}",
            download=processed,
            output_schema=SOURCE_CHAT_SCHEMA,
        )
        steps[f"{SOURCE_PREFIX}/{iteration}"] = download, audit, processed, normalized
    return steps
