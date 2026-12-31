# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert the cleared long-context ordinality rows into exact-answer tasks.

Each row is one generated long-context document with a single question about an ordinal position or a
counted item list. The row carries its chat messages, the accepted answers and whether case is ignored.
Conversion binds the row's own ``verifyit.ExactSpec`` over those answers. Every prompt asks the solver
to put its answer in ``\\boxed{...}``, so the reply is read as ``Boxed``: the last ``\\boxed{...}``
when the reply carries one and the whole message when it does not, which keeps a bare accepted answer
scoring one. ``Boxed`` also appends the user turn "Put your final answer within \\boxed{}." after the
row's own prompt; it repeats the prompt's own contract, so the extra turn is accepted. The golden
control replies with the accepted answer, and an empty reply scores zero by the spec's
``EmptyOutputPolicy.ZERO``.

The splits are document-disjoint by ``source_doc_id``, but train rows can still carry a large block of
text from the same document family as an eval row. A one-pass shared-segment filter freezes that
decision: ``overlap_filter`` drops every train task that covers at least 5% of any single eval task's
distinct >=50-character segments, and its report is pinned here by URI and SHA-256. Conversion rejects
exactly the pinned ids, so the Stage 3 receipt carries the filter and its counts.
"""

import hashlib
import json
from functools import lru_cache
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import Boxed, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow
from verifyit.spec import EmptyOutputPolicy, ExactSpec

DATASET = "lc-ordinality"
RELEASE = "2026.12.28-v2"
ROOT = f"s3://marin-us-east-02a/marin/rl-data/{DATASET}/{RELEASE}"
BUILD_REPORT = "build_report.json"
LICENSE_CARD = "LICENSE.json"
BUILDER = "marin-community/marin-logbooks"
BUILDER_COMMIT = "48f94a37b21"
ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/195"
VERSION = "2026.12.28.1"
OVERLAP_FILTER_URI = "s3://marin-us-east-02a/marin/scratch/atlas-manager/reingest-lcord/overlap/filter-20261231.json"
OVERLAP_FILTER_SHA256 = "16c18620be4b32afee09d7583348947d6929d86d93084fabdeedb9a1ccb0c1f3"
OVERLAP_REJECTION_REASON = "eval_shared_segment_overlap"
"""Rejection reason for a train row the release's shared-segment overlap filter drops."""
TRAIN_SPLIT = "train"
EVAL_SPLIT = "eval"
SPLITS = (TRAIN_SPLIT, EVAL_SPLIT)
ROLES = frozenset({"system", "user", "assistant"})
TASK_TAGS = ("rlvr", "single-turn", "long-context", "ordinality")
"""The tags every task of the release carries; the eval split adds its own evaluation tags."""
DESCRIPTIVE_LABELS = (
    "split",
    "regime",
    "format",
    "task_type",
    "domain",
    "category",
    "placement",
    "length_bucket",
    "prompt_tokens",
    "num_instances",
    "num_distractors",
    "target_ordinal",
    "target_position_frac",
)
"""Row columns copied into the task's labels; answers and instance lists stay out."""


def _decode(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _events(value: Any, task_id: str) -> tuple[TextMessage, ...]:
    """The row's OpenAI chat messages as conversation events."""
    messages = _decode(value)
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{task_id}: messages_json is not a non-empty list")
    events: list[TextMessage] = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError(f"{task_id}: message is not an object with text content")
        role = str(message.get("role") or "")
        if role not in ROLES:
            raise ValueError(f"{task_id}: unsupported role {role!r}")
        events.append(TextMessage(role=role, content=message["content"]))
    if events[-1].role == "assistant":
        raise ValueError(f"{task_id}: messages_json ends with an assistant message")
    if not any(event.role == "user" for event in events):
        raise ValueError(f"{task_id}: messages_json has no user message")
    return tuple(events)


def _expected(value: Any, task_id: str) -> tuple[str, ...]:
    """The accepted answers, in the order the row's spec lists them."""
    expected = _decode(value)
    if not isinstance(expected, list) or not expected:
        raise ValueError(f"{task_id}: expected_json is not a non-empty list")
    if not all(isinstance(item, str) and item.strip() for item in expected):
        raise ValueError(f"{task_id}: expected_json holds an empty or non-string entry")
    return tuple(expected)


def exact_spec(data: dict[str, Any], task_id: str) -> ExactSpec:
    """The row's announced exact-match contract over its accepted answers."""
    return ExactSpec(
        expected=_expected(data.get("expected_json"), task_id),
        ignore_case=bool(data.get("ignore_case")),
        ignore_whitespace=True,
        ordered=True,
        strip_outer_whitespace=True,
        substring=False,
        empty_output=EmptyOutputPolicy.ZERO,
    )


def _task_tags(split: str, data: dict[str, Any]) -> tuple[str, ...]:
    tags = [*TASK_TAGS]
    if split == EVAL_SPLIT:
        tags.insert(0, EVAL_SPLIT)
    for column, prefix in (("regime", "regime"), ("task_type", "task_type"), ("domain", "domain")):
        value = str(data.get(column) or "").strip()
        if value:
            tags.append(f"{prefix}:{value}")
    return tuple(tags)


def _labels(data: dict[str, Any]) -> dict[str, str]:
    return {
        column: str(data[column])
        for column in DESCRIPTIVE_LABELS
        if data.get(column) is not None and str(data.get(column)).strip()
    }


def convert_row(row: RawRow, *, split: str) -> TaskSpec | ImportRejection:
    """Lower one row of ``split`` into a task whose own grader is the row's exact-match spec."""
    if split not in SPLITS:
        raise ValueError(f"unsupported split {split!r}")
    data = dict(row.data)
    task_id = str(data.get("task_id") or "").strip()
    if not task_id:
        return source_defect("missing_task_id", "row carries no task_id")
    if str(data.get("split") or "").strip() != split:
        return source_defect("wrong_split", f"{task_id}: row declares split {data.get('split')!r}")
    if split == TRAIN_SPLIT and task_id in excluded_train_task_ids():
        return source_defect(OVERLAP_REJECTION_REASON, task_id)
    if not str(data.get("gold_answer") or "").strip():
        return source_defect("missing_gold_answer", task_id)
    try:
        events = _events(data.get("messages_json"), task_id)
        spec = exact_spec(data, task_id)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        return source_defect("malformed_row", str(error))
    package = verifyit_package(spec)
    # The prompt states a boxed contract, so the grader reads the boxed answer rather than the
    # whole message: with ``StatedFormat`` every boxed reply compared its wrapper and scored zero.
    task = conversation_task(row, events=events, package=package, answer_format=Boxed())
    return task.model_copy(
        update={
            "id": task_id,
            "tags": _task_tags(split, data),
            "labels": _labels(data),
        }
    )


@lru_cache(maxsize=1)
def excluded_train_task_ids() -> frozenset[str]:
    """The train task ids the pinned one-pass 5% shared-segment filter drops.

    The list is a curation artifact rather than a row property: it was computed by
    ``overlap_filter.write_report`` from the two pinned split files and is pinned here by URI and
    SHA-256 so conversion, and the Stage 3 receipt it produces, stay reproducible.
    """
    with StoragePath(OVERLAP_FILTER_URI).open("rb") as handle:
        payload = handle.read()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != OVERLAP_FILTER_SHA256:
        raise ValueError(f"{OVERLAP_FILTER_URI}: sha256 {actual} does not match the declared pin")
    return frozenset(json.loads(payload)["dropped_train_task_ids"])


def convert_train(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    del context
    return convert_row(row, split=TRAIN_SPLIT)


def convert_eval(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    del context
    return convert_row(row, split=EVAL_SPLIT)


CONTROLS = Controls(golden=reference_reply)
"""The golden control replies with the row's accepted answer; the spec's empty-output policy scores the
default empty control zero.

``run_controls`` grades one control submission per sampled task and prefers ``golden``, so a source
cannot also declare a ``negative`` control; the box-reading negative case is covered by
``test_a_boxed_reply_scores_one_and_a_wrong_final_box_scores_zero`` instead."""
