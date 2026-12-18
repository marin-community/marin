# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One rollout's record: the full attempt evidence, its grade, and how it is checkpointed and resumed."""

import gzip
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import GradedRollout
from taskcompendium.grading_result import GradeResult, Outcome

KEPT_GRADED = "graded"
KEPT_PARTIAL = "partial"
RETRIED = "retried"

KEPT_SUFFIX = ".kept.json.gz"
RETRIED_SUFFIX = ".json.gz"


@dataclass(frozen=True)
class RolloutRecord:
    """Everything one attempt produced, including a failed try that will be retried."""

    task_id: str
    task_sha256: str
    task_index: int
    source_dataset: str
    source_revision: str
    attempt: int
    try_index: int
    rollout_id: str
    status: str
    stop_reason: str | None
    conversations: list[dict[str, Any]]
    tool_definitions: list[dict[str, Any]]
    turns: int
    tool_calls: int
    finish_reasons: list[str]
    prompt_tokens: int
    completion_tokens: int
    grade_status: str
    grade_reward: float | None
    grade_error: str | None
    grade_diagnostics: dict[str, Any]
    grade_source: str | None
    failure: dict[str, Any] | None
    metrics: dict[str, Any]
    sampling: dict[str, Any]
    server: dict[str, Any]
    started_at: str
    duration_seconds: float
    job_id: str
    commit: str
    notes: list[str] = field(default_factory=list)

    @property
    def solved(self) -> bool:
        return self.grade_status == Outcome.GRADED.value and (self.grade_reward or 0.0) >= 1.0

    @property
    def kept(self) -> bool:
        return self.status in (KEPT_GRADED, KEPT_PARTIAL)


def lift_reasoning(conversations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put each turn's thinking beside its message.

    The server returns thinking in the message's ``reasoning`` field, which the chat transport keeps in
    the turn metadata so the next request does not send it back. The record keeps it on the message.
    """
    for conversation in conversations:
        by_index = {step["message_index"]: step for step in conversation["steps"]}
        for index, message in enumerate(conversation["messages"]):
            step = by_index.get(index)
            if message.get("role") != "assistant" or step is None or message.get("reasoning_content"):
                continue
            reasoning = (step.get("metadata") or {}).get("reasoning")
            if reasoning:
                message["reasoning_content"] = reasoning
    return conversations


def _conversation_record(conversation: Any) -> dict[str, Any]:
    return {
        "messages": [dict(message) for message in conversation.messages],
        "steps": [
            {
                "message_index": step.message_index,
                "stop_reason": step.turn.stop_reason,
                "usage": asdict(step.turn.usage) if step.turn.usage is not None else None,
                "metadata": step.turn.metadata,
                "request_options": step.request_options,
                "transition": {
                    "done": step.transition.done,
                    "observations": list(step.transition.observations),
                    "metrics": step.transition.metrics,
                },
            }
            for step in conversation.steps
        ],
    }


def conversation_records(rollout: Any) -> list[dict[str, Any]]:
    """The chat of each conversation with its per-turn evidence, thinking beside its message."""
    return lift_reasoning([_conversation_record(conversation) for conversation in rollout.conversations])


def build_record(
    *,
    task_id: str,
    task_sha256: str,
    task_index: int,
    source: dict[str, str],
    attempt: int,
    try_index: int,
    result: GradedRollout,
    sampling: dict[str, Any],
    server: dict[str, Any],
    started_at: str,
    duration_seconds: float,
    job_id: str,
    commit: str,
    status: str,
    notes: list[str],
) -> RolloutRecord:
    """Flatten one attempt's rollout, grade, and provenance into the recorded row."""
    rollout = result.rollout
    grade: GradeResult = result.grade
    conversations = conversation_records(rollout)
    steps = [step for conversation in conversations for step in conversation["steps"]]
    tool_definitions = steps[0]["request_options"].get("tools", []) if steps else []
    tool_calls = sum(
        len(message.get("tool_calls") or []) for conversation in conversations for message in conversation["messages"]
    )
    usage = [step["usage"] for step in steps if step["usage"] is not None]
    return RolloutRecord(
        task_id=task_id,
        task_sha256=task_sha256,
        task_index=task_index,
        source_dataset=source["dataset"],
        source_revision=source["revision"],
        attempt=attempt,
        try_index=try_index,
        rollout_id=rollout.rollout_id,
        status=status,
        stop_reason=rollout.stop_reason,
        conversations=conversations,
        tool_definitions=tool_definitions,
        turns=len(steps),
        tool_calls=tool_calls,
        finish_reasons=[step["stop_reason"] for step in steps],
        prompt_tokens=sum(item["prompt_tokens"] for item in usage),
        completion_tokens=sum(item["completion_tokens"] for item in usage),
        grade_status=grade.status.value,
        grade_reward=grade.reward,
        grade_error=grade.error,
        grade_diagnostics=dict(grade.diagnostics),
        grade_source=result.grade_source.value if result.grade_source is not None else None,
        failure=rollout.failure.model_dump(mode="json") if rollout.failure is not None else None,
        metrics=dict(rollout.metrics),
        sampling=sampling,
        server=server,
        started_at=started_at,
        duration_seconds=duration_seconds,
        job_id=job_id,
        commit=commit,
        notes=list(notes),
    )


_TRIES_ROOT: list[str] = []


def configure_tries(root: str) -> None:
    """Set the prefix that holds this run's checkpointed attempts."""
    _TRIES_ROOT.clear()
    _TRIES_ROOT.append(root)


def part_path(record: RolloutRecord) -> str:
    """The durable object of one try; a kept try carries the suffix that marks it terminal."""
    root = _tries_root().rstrip("/")
    suffix = KEPT_SUFFIX if record.kept else RETRIED_SUFFIX
    return f"{root}/task={record.task_id}/attempt={record.attempt}/try={record.try_index}{suffix}"


def _tries_root() -> str:
    if not _TRIES_ROOT:
        raise RuntimeError("The checkpoint prefix is not configured")
    return _TRIES_ROOT[0]


def write_record(record: RolloutRecord) -> str:
    """Write one try durably, so a restart keeps everything that finished."""
    url = part_path(record)
    payload = gzip.compress(json.dumps(asdict(record), allow_nan=False).encode())
    with StoragePath(url).open("wb") as handle:
        handle.write(payload)
    return url


@dataclass(frozen=True, order=True)
class AttemptKey:
    task_id: str
    attempt: int


@dataclass(frozen=True)
class AttemptState:
    """What the checkpoint already holds for one attempt."""

    kept: bool
    tries: int
    kept_url: str | None = None


def completed_attempts(root: str) -> dict[AttemptKey, AttemptState]:
    """Read the checkpoint: which attempts are terminal and how many tries the others spent."""
    state: dict[AttemptKey, AttemptState] = {}
    for url in StoragePath(f"{root.rstrip('/')}/task=*/attempt=*/try=*").glob():
        task_id, attempt, try_index, kept = parse_part_url(str(url))
        key = AttemptKey(task_id, attempt)
        previous = state.get(key, AttemptState(False, 0))
        state[key] = AttemptState(
            previous.kept or kept,
            max(previous.tries, try_index),
            str(url) if kept else previous.kept_url,
        )
    return state


def failed_record_urls(state: dict[AttemptKey, AttemptState]) -> list[str]:
    """The kept records of attempts that ended on infrastructure, which a later pass may reopen."""
    return [attempt.kept_url for attempt in state.values() if attempt.kept and attempt.kept_url is not None]


def parse_part_url(url: str) -> tuple[str, int, int, bool]:
    parts = url.rstrip("/").split("/")
    task_id = parts[-3].removeprefix("task=")
    attempt = int(parts[-2].removeprefix("attempt="))
    name = parts[-1].removeprefix("try=")
    if name.endswith(KEPT_SUFFIX):
        return task_id, attempt, int(name.removesuffix(KEPT_SUFFIX)), True
    if name.endswith(RETRIED_SUFFIX):
        return task_id, attempt, int(name.removesuffix(RETRIED_SUFFIX)), False
    raise ValueError(f"Not a checkpoint object: {url}")


def read_record(url: str) -> RolloutRecord:
    with StoragePath(url).open("rb") as handle:
        return RolloutRecord(**json.loads(gzip.decompress(handle.read())))
