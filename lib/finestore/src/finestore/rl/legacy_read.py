# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only, in-memory conversion from legacy evaluation and RL rollout storage.

Isolates all historical ("before") rollout storage knowledge in one module so canonical readers
can transparently serve unmigrated roots during the bulk migration soak window and
``experiments/evaluation/migrations/zephyr_migrate_rollouts.py`` reuses the exact same converters.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from rltypes.grading import GradeResult, GraderProcess, GraderSource, GradeVerdict, GradingFailure, Outcome
from rltypes.rollouts import ChatMessage as RolloutChatMessage
from rltypes.rollouts import ToolCall
from rltypes.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition

from finestore.layout import FormatVersionError, SystemColumns, parse_uri
from finestore.migrations import LEGACY_READ_FORMAT_VERSION, LegacyReadView
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    LEGACY_ROLLOUT_TABLES,
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    ModelGeneration,
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutMessage,
    RolloutMetric,
    RolloutOutcome,
    RolloutPhase,
    RolloutTokenUsage,
    RolloutView,
    ScoredChoice,
    TaskInputRow,
    rollout_failure,
    rollout_grade,
    rollout_json,
    rollout_message,
    rollout_message_from_dict,
)
from finestore.rl.strata import TaskEvaluationIdentity, TaskStrata

logger = logging.getLogger(__name__)

# Historical ("before") storage names retained in one place for in-memory reads and bulk migration.
LEGACY_ATTEMPTS_TABLE = "evaluation_attempts"
LEGACY_SAMPLES_TABLE = "samples"
LEGACY_STEPS_TABLE = "steps"
LEGACY_ROLLOUTS_TABLE = "rollouts_v1"
LEGACY_EVALUATIONS_TABLE = "evaluations"
LEGACY_EVALUATION_TRACES_TABLE = "evaluation_traces"
LEGACY_FILTER_COLUMN = "filter"
LEGACY_TRIAL_ID_COLUMN = "trial_id"
LEGACY_SAMPLES_PREFIX = "samples_"
LEGACY_SAMPLES_SUFFIX = ".parquet"

EVALUATION_RUN_OBJECT = "evaluation/run.json"
EVALUATION_SELECTIONS_TABLE = "evaluation_selection"
REUSED_FROM_RUN = "reused_response_from_run"
RESPONSE_SOURCES = "response_sources"
_EVAL_ONLY_STEP = -1
_EVALUATION_SCHEMA_VERSION = 4
_NON_SCORING_SETTINGS = frozenset({"concurrency", "task_evidence"})
_NON_SCORING_DEADLINES = frozenset({"model_turn_timeout", "total_turn_timeout", "attempt_timeout"})
_FILTER_PRIORITY = ("flexible-extract",)

_KIND_MC = "multiple_choice"
_KIND_AGENTIC = "agentic"
_ARCHIVE_URI_PREFIX = "finestore://"
_SYSTEM_COLUMNS = frozenset(column.value for column in SystemColumns)
_LEGACY_STATUS_MAP = {"verified": Outcome.GRADED.value, "error": Outcome.INFRA_ERROR.value}
_EXTRA_LEGACY_OUTCOMES = {
    "ok": Outcome.GRADED,
    "pass": Outcome.GRADED,
    "passed": Outcome.GRADED,
    "fail": Outcome.GRADED,
    "failed": Outcome.GRADED,
    "scored": Outcome.GRADED,
    "timeout": Outcome.INFRA_ERROR,
    "exception": Outcome.INFRA_ERROR,
    "invalid": Outcome.INVALID_TASK,
    "ungraded": Outcome.UNAVAILABLE,
}

_WARNED_LEGACY_ROOTS_MAX = 1024
_warned_legacy_roots: OrderedDict[tuple[str, tuple[str, ...]], None] = OrderedDict()
_warned_lock = threading.Lock()


@dataclass(frozen=True)
class LegacySampleFile:
    source: str
    relative_path: str
    size: int


def legacy_sample_files(results_path: str) -> tuple[LegacySampleFile, ...]:
    """List legacy ``samples_*.parquet`` files beneath ``results_path``."""
    root = StoragePath(results_path)
    if not root.exists():
        raise FileNotFoundError(results_path)
    files: list[LegacySampleFile] = []
    for directory, _, names in root.walk():
        for name in names:
            if name.startswith(LEGACY_SAMPLES_PREFIX) and name.endswith(LEGACY_SAMPLES_SUFFIX):
                src = directory / name
                rel_root = (
                    dataclasses.replace(root, scheme=src.scheme, netloc=src.netloc, rooted=src.rooted)
                    if root.is_local and src.is_local
                    else root
                )
                files.append(LegacySampleFile(str(src), src.relative_to(rel_root), src.size()))
    return tuple(sorted(files, key=lambda item: item.source))


class LooseSamplesView:
    """Read-only view for historical directories holding loose ``samples_*.parquet`` files."""

    def __init__(self, root: str, files: tuple[LegacySampleFile, ...]) -> None:
        self.root = root
        self.files = files

    def table_names(self) -> tuple[str, ...]:
        return ()

    def list_shards(self, table: str) -> list[Any]:
        del table
        return []

    def scan(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> pa.Table | None:
        del table, columns, where
        return None

    def iter_rows(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        where: list[tuple[str, str, object]] | None = None,
    ) -> Generator[dict, None, None]:
        del table, columns, where
        return
        yield  # pragma: no cover

    def point(self, table: str, **keys: Any) -> dict | None:
        del table, keys
        return None

    def read_blob(self, name: str) -> bytes | None:
        del name
        return None

    def read_blobs(self, names: Sequence[str]) -> dict[str, bytes]:
        del names
        return {}

    def blob_metadata(self, name: str) -> dict[str, object] | None:
        del name
        return None

    def resolve(self, uri: str) -> bytes | None:
        ref = parse_uri(uri)
        if ref is None:
            raise ValueError(f"not a finestore:// reference: {uri!r}")
        return None

    def is_sealed(self) -> bool:
        return True


def open_legacy_compatible_view(root: str) -> ReadView | LegacyReadView | LooseSamplesView:
    """Open a v2 ReadView, falling back to format-v1 LegacyReadView or LooseSamplesView for loose parquets."""
    try:
        view = ReadView(root)
    except FormatVersionError as exc:
        if exc.found != LEGACY_READ_FORMAT_VERSION:
            raise
        return LegacyReadView(root)
    if view.token is None and not view.table_names():
        path = StoragePath(root)
        if path.exists():
            files = legacy_sample_files(root)
            if files:
                return LooseSamplesView(root, files)
    return view


def has_legacy_rollout_storage(view: RolloutView) -> bool:
    """Return True when ``view`` holds unmigrated legacy evaluation or RL rollout data."""
    if isinstance(view, LooseSamplesView):
        return bool(view.files)
    tables = set(view.table_names())
    if tables & LEGACY_ROLLOUT_TABLES:
        return True
    return ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(EVALUATION_RUN_OBJECT) is not None


def _legacy_warning_tables(view: RolloutView) -> tuple[str, ...]:
    if isinstance(view, LooseSamplesView):
        return (f"{LEGACY_SAMPLES_PREFIX}*{LEGACY_SAMPLES_SUFFIX}",)
    tables = set(view.table_names())
    if legacy := sorted(tables & LEGACY_ROLLOUT_TABLES):
        return tuple(legacy)
    if ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(EVALUATION_RUN_OBJECT) is not None:
        return (EVALUATION_RUN_OBJECT,)
    return ()


def _warn_legacy_read_once(view: RolloutView) -> None:
    legacy_tables = _legacy_warning_tables(view)
    if not legacy_tables:
        return
    key = (view.root, legacy_tables)
    with _warned_lock:
        if key in _warned_legacy_roots:
            return
        if len(_warned_legacy_roots) >= _WARNED_LEGACY_ROOTS_MAX:
            _warned_legacy_roots.popitem(last=False)
        _warned_legacy_roots[key] = None
    logger.warning(
        "Reading unmigrated legacy rollout storage in memory: root=%s tables=%s",
        view.root,
        list(legacy_tables),
    )


# Shared pure helpers


def _canonical_sha256(row: Mapping[str, Any]) -> str:
    document = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(document.encode()).hexdigest()


def _scoring_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    scoring = {key: value for key, value in settings.items() if key not in _NON_SCORING_SETTINGS}
    if "limits" in scoring and isinstance(scoring["limits"], Mapping):
        scoring["limits"] = {key: value for key, value in scoring["limits"].items() if key not in _NON_SCORING_DEADLINES}
    return scoring


def curated_run_attempt_id(upgraded_run: Mapping[str, Any]) -> str:
    """Compute the canonical attempt_id for a curated evaluation run descriptor."""
    if "config" in upgraded_run and isinstance(upgraded_run["config"], Mapping):
        described = {key: value for key, value in upgraded_run.items() if key != RESPONSE_SOURCES}
        return _canonical_sha256({**described, "config": _scoring_settings(upgraded_run["config"])})
    return _canonical_sha256(upgraded_run)


def upgrade_protocol_dict(payload: Any) -> Any:
    """Upgrade a schema-3 protocol dict to schema 4 in memory."""
    if isinstance(payload, Mapping):
        result = dict(payload)
        if result.get("schema_version") == 3:
            result.pop("expected_population", None)
            result["schema_version"] = _EVALUATION_SCHEMA_VERSION
        return result
    return payload


def upgrade_run_doc(run_doc: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return ``(upgraded_run_doc, changed)`` with any schema-3 protocols upgraded to schema 4."""
    raw_datasets = list(run_doc.get("datasets", ()))
    upgraded_datasets = [
        {**entry, "protocol": upgrade_protocol_dict(entry["protocol"])} if "protocol" in entry else dict(entry)
        for entry in raw_datasets
    ]
    return {**run_doc, "datasets": upgraded_datasets}, upgraded_datasets != raw_datasets


def _protocol_primary_passed(
    protocol: Mapping[str, Any], score: float | None, grade_passed: bool | None = None
) -> bool | None:
    primary_metric = protocol["primary_metric"]
    primary_kind = next(
        (metric.get("kind") for metric in protocol.get("metrics", ()) if metric.get("name") == primary_metric),
        None,
    )
    if primary_kind == "binary" and score is not None:
        return score == 1
    return grade_passed


def _primary_filter(filters: Iterable[str]) -> str | None:
    names = {name for name in filters if name}
    if not names:
        return None
    for preferred in _FILTER_PRIORITY:
        if preferred in names:
            return preferred
    return min(names)


def strip_system_columns(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _SYSTEM_COLUMNS}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _loads_json(text: str | None) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _scores_close(left: float | None, right: float | None) -> bool:
    return (
        (left is None and right is None)
        if (left is None or right is None)
        else math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)
    )


def _coerce_outcome(raw: str | Outcome | None) -> Outcome:
    if isinstance(raw, Outcome):
        return raw
    if raw is None:
        return Outcome.UNAVAILABLE
    norm = _LEGACY_STATUS_MAP.get(raw.strip().lower(), raw.strip().lower())
    try:
        return Outcome(norm)
    except ValueError:
        if norm in _EXTRA_LEGACY_OUTCOMES:
            return _EXTRA_LEGACY_OUTCOMES[norm]
        raise ValueError(f"Unrecognized legacy outcome: {raw!r}") from None


def finite_metrics(values: Mapping[str, Any] | Iterable[tuple[Any, Any]] | None) -> dict[str, float]:
    if not values:
        return {}
    items = values.items() if isinstance(values, Mapping) else values
    return {
        str(k): float(v) for k, v in items if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }


def _token_usage(prompt_tokens: int | None, completion_tokens: int | None) -> RolloutTokenUsage | None:
    return (
        None
        if (prompt_tokens is None and completion_tokens is None)
        else RolloutTokenUsage(prompt_tokens=int(prompt_tokens or 0), completion_tokens=int(completion_tokens or 0))
    )


def _task_grade(status: Outcome, score: float | None, passed: bool | None, **kwargs: Any) -> RolloutGrade:
    verdict = GradeVerdict.NOT_REPORTED if passed is None else (GradeVerdict.PASS if passed else GradeVerdict.FAIL)
    return RolloutGrade(source=GraderSource.TASK_GRADING, status=status, score=score, verdict=verdict, **kwargs)


def _build_failure(
    raw_failure: Any, *, diagnostics: Any = None, fallback_exception: str | None = None
) -> RolloutFailure | None:
    extra = (
        diagnostics
        if isinstance(diagnostics, Mapping)
        else ({"failure_evidence": diagnostics} if diagnostics is not None else None)
    )
    if isinstance(raw_failure, Mapping):
        return rollout_failure(ErrorIdentity.model_validate(raw_failure), extra_diagnostics=extra)
    if not fallback_exception:
        return None
    return rollout_failure(
        ErrorIdentity(
            exception_type=fallback_exception,
            category=ErrorCategory.INFRASTRUCTURE,
            retry_disposition=RetryDisposition.TRANSIENT,
        ),
        extra_diagnostics=extra,
    )


def _grade_result_from_dict(raw_grade: Mapping[str, Any], *, fallback_status: Outcome) -> GradeResult:
    """Parse a legacy serialized ``GradeResult`` mapping into a typed ``GradeResult``."""
    reward = raw_grade.get("reward") if "reward" in raw_grade else raw_grade.get("score")
    raw_detail: Any = raw_grade.get("detail")
    raw_failure = raw_grade.get("failure")
    raw_process = raw_grade.get("process")
    raw_diag = raw_grade.get("diagnostics")
    score_min = raw_grade.get("score_min")
    score_max = raw_grade.get("score_max")
    setup_seconds = raw_grade.get("verifier_setup_seconds")
    return GradeResult(
        status=_coerce_outcome(raw_grade.get("status") or fallback_status),
        reward=None if reward is None else float(reward),
        error=raw_grade.get("error") if "error" in raw_grade else raw_grade.get("reason"),
        detail=dict(raw_detail) if isinstance(raw_detail, Mapping) else raw_detail,
        passed=raw_grade.get("passed"),
        diagnostics=dict(raw_diag) if isinstance(raw_diag, Mapping) else {},
        failure=GradingFailure(raw_failure) if raw_failure else None,
        score_min=0.0 if score_min is None else float(score_min),
        score_max=1.0 if score_max is None else float(score_max),
        verifier_setup_seconds=0.0 if setup_seconds is None else float(setup_seconds),
        duration_seconds=raw_grade.get("duration_seconds"),
        process=GraderProcess.model_validate(raw_process) if raw_process else None,
    )


def _single_conversation(attempt_id: str, rollout_id: str, messages: list[RolloutMessage]) -> RolloutConversation | None:
    return (
        RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=messages)
        if messages
        else None
    )


def _usage_from_conversations(conversations: Sequence[RolloutConversation]) -> RolloutTokenUsage | None:
    prompt_total = completion_total = 0
    found = False
    for conv in conversations:
        for entry in conv.generated_messages():
            if (gen := entry.generation) is None:
                continue
            if gen.usage is not None:
                prompt_total, completion_total, found = (
                    prompt_total + gen.usage.prompt_tokens,
                    completion_total + gen.usage.completion_tokens,
                    True,
                )
            elif gen.prompt_token_ids is not None or gen.response_token_ids is not None:
                prompt_total, completion_total, found = (
                    prompt_total + len(gen.prompt_token_ids or ()),
                    completion_total + len(gen.response_token_ids or ()),
                    True,
                )
    return RolloutTokenUsage(prompt_tokens=prompt_total, completion_tokens=completion_total) if found else None


def extract_metric_weights(detail: Any) -> dict[str, float] | None:
    raw = detail.get("metric_weights") if isinstance(detail, Mapping) else None
    return {str(k): float(v) for k, v in raw.items()} if isinstance(raw, Mapping) else None


def _scored_choices(sample: Mapping[str, Any], gold: set[int]) -> list[ScoredChoice]:
    raw_choices = sample["choices"]
    assert isinstance(raw_choices, list)
    sel = sample.get("model_choice")
    return [
        ScoredChoice(
            label=str(c["label"]),
            text=str(c["text"]),
            loglikelihood=c.get("loglikelihood"),
            is_greedy=c.get("is_greedy"),
            is_target=i in gold,
            is_selected=sel == i,
        )
        for i, c in enumerate(raw_choices)
    ]


def _messages_from_sample(
    sample: Mapping[str, Any], *, stop_reason: str | None = None, usage: RolloutTokenUsage | None = None
) -> list[RolloutMessage]:
    msgs: list[RolloutMessage] = []
    if (prompt_msgs := sample.get("prompt_messages")) is not None:
        msgs.extend(
            rollout_message(RolloutChatMessage(role=str(m.get("role") or "user"), content=m.get("content")))
            for m in prompt_msgs
            if isinstance(m, Mapping)
        )
    elif sample.get("prompt_text") is not None:
        msgs.append(rollout_message(RolloutChatMessage(role="user", content=str(sample["prompt_text"]))))
    if sample.get("output") is not None:
        msgs.append(
            rollout_message(
                RolloutChatMessage(role="assistant", content=str(sample["output"])),
                ModelGeneration(stop_reason=stop_reason, usage=usage),
            )
        )
    return msgs


def _extract_groups(item: Mapping[str, Any], sample: Mapping[str, Any]) -> dict[str, str] | None:
    raw = item.get("groups") or (_as_mapping(_loads_json(sample["doc"])).get("groups") if sample.get("doc") else None)
    return {str(k): str(v) for k, v in raw.items() if v is not None} or None if isinstance(raw, Mapping) else None


def conversation_from_legacy_evidence(raw: Mapping[str, Any]) -> RolloutConversation:
    """Decode either a canonical ``RolloutConversation`` dict or a legacy ``steps`` evidence dict."""
    if "steps" not in raw:
        return RolloutConversation.model_validate(raw)
    turns: dict[int, ModelGeneration] = {}
    for step in raw.get("steps") or ():
        idx = step["message_index"] if "message_index" in step else len(step["messages"]) - 1
        turn = _as_mapping(step.get("turn"))
        raw_usage, meta, raw_msg = (
            _as_mapping(turn.get("usage")),
            _as_mapping(turn.get("metadata")),
            _as_mapping(turn.get("message")),
        )
        raw_text, raw_lp = turn.get("text"), turn.get("logprobs")
        turns[idx] = ModelGeneration(
            prompt_token_ids=list(turn.get("prompt_token_ids") or ()),
            response_token_ids=list(turn.get("response_token_ids") or ()),
            request_options_json=rollout_json(step.get("request_options") or {}),
            logprobs=None if raw_lp is None else list(raw_lp),
            stop_reason=turn.get("stop_reason") or "",
            response_text=None if raw_text is None or raw_text == raw_msg.get("content") else raw_text,
            reasoning=turn.get("reasoning") if turn.get("reasoning") is not None else meta.get("reasoning"),
            refusal=turn.get("refusal") if turn.get("refusal") is not None else meta.get("refusal"),
            usage=(
                _token_usage(raw_usage.get("prompt_tokens"), raw_usage.get("completion_tokens")) if raw_usage else None
            ),
        )
    msgs = [rollout_message_from_dict(m, turns.get(i)) for i, m in enumerate(raw.get("messages") or ())]
    return RolloutConversation(attempt_id="", rollout_id="", conversation_index=0, messages=msgs)


# --------------------------------------------------------------------------------------------------
# 1. Curated evaluation conversion
# --------------------------------------------------------------------------------------------------


def _curated_grades(
    attempt: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    sample: Mapping[str, Any],
    raw_blob: Mapping[str, Any],
    raw_convs: Sequence[Any],
    raw_grade: Mapping[str, Any] | None,
    metrics_dict: Mapping[str, float],
    outcome_status: Outcome,
    is_likelihood: bool,
) -> list[RolloutGrade]:
    s_grade = _as_mapping(sample.get("grading")) if sample.get("grading") is not None else None
    primary_metric = str(protocol["primary_metric"])
    if is_likelihood:
        score = metrics_dict.get(primary_metric, s_grade.get("score") if s_grade else None)
        detail = (
            raw_blob.get("scores")
            if raw_blob.get("scores") is not None
            else (_loads_json(s_grade.get("detail")) if s_grade else None)
        )
        return [
            _task_grade(
                outcome_status,
                score,
                _protocol_primary_passed(protocol, score),
                reason=attempt.get("error") or raw_blob.get("error"),
                method="taskcompendium:likelihood",
                metric=primary_metric,
                detail_json=rollout_json(detail) if detail is not None else None,
            )
        ]
    if raw_grade is not None:
        grade = _grade_result_from_dict(raw_grade, fallback_status=outcome_status)
        g_detail = grade.detail
        extracted: Any = g_detail.get("extracted") if isinstance(g_detail, Mapping) else None
        if extracted is None:
            extracted = sample.get("extracted")
        if extracted is not None and not isinstance(extracted, str):
            extracted = json.dumps(extracted, allow_nan=False)
        extra_diag: dict[str, Any] = {}
        steps = _as_mapping(raw_convs[0]).get("steps") or () if len(raw_convs) == 1 else ()
        meta = _as_mapping(_as_mapping(steps[0]).get("turn")).get("metadata") or {} if len(steps) == 1 else {}
        if (
            raw_msg := (
                raw_blob.get("evaluation_raw_message")
                if raw_blob.get("evaluation_raw_message") is not None
                else meta.get("evaluation_raw_message")
            )
        ) is not None:
            extra_diag["evaluation_raw_message"] = raw_msg
        if (req_sha := raw_blob.get("evaluation_request_sha256") or meta.get("evaluation_request_sha256")) is not None:
            extra_diag["evaluation_request_sha256"] = req_sha
        elif (rec_req := raw_blob.get("evaluation_request") or meta.get("evaluation_request")) is not None:
            extra_diag["evaluation_request_sha256"] = _canonical_sha256(rec_req)
        if raw_blob.get("reused_response_from_retry") is not None:
            extra_diag["reused_response_from_retry"] = raw_blob["reused_response_from_retry"]
        method = (
            str(s_grade["method"])
            if s_grade and s_grade.get("method")
            else f"taskcompendium:{_as_mapping(_as_mapping(raw_blob.get('task')).get('grader')).get('kind', 'grader')}"
        )
        return [
            rollout_grade(
                grade,
                GraderSource.TASK_GRADING,
                method=method,
                metric=primary_metric,
                extracted=extracted,
                metric_weights=extract_metric_weights(g_detail),
                extra_diagnostics=extra_diag or None,
            )
        ]
    if s_grade is not None:
        detail = _loads_json(s_grade.get("detail"))
        if isinstance(detail, dict) and isinstance(detail.get("detail"), dict):
            detail = detail["detail"]
        return [
            _task_grade(
                outcome_status,
                s_grade.get("score"),
                s_grade["passed"] if s_grade.get("passed") is not None else sample.get("correct"),
                reason=attempt.get("error"),
                method=s_grade.get("method"),
                metric=s_grade.get("metric") or primary_metric,
                filter=s_grade.get("filter"),
                extracted=sample.get("extracted"),
                metric_weights=extract_metric_weights(detail),
                detail_json=None if detail is None else rollout_json(detail),
            )
        ]
    return []


def _curated_conversations(
    attempt: Mapping[str, Any],
    *,
    attempt_id: str,
    rollout_id: str,
    raw_blob: Mapping[str, Any],
    sample: Mapping[str, Any],
    is_likelihood: bool,
    stop_reason: str | None,
    explicit_usage: RolloutTokenUsage | None,
) -> list[RolloutConversation]:
    del attempt
    raw_convs: list[Any] = raw_blob["conversations"] if isinstance(raw_blob.get("conversations"), list) else []
    if raw_convs:
        return [
            conversation_from_legacy_evidence(raw).model_copy(
                update={"attempt_id": attempt_id, "rollout_id": rollout_id, "conversation_index": i}
            )
            for i, raw in enumerate(raw_convs)
        ]
    item = _as_mapping(raw_blob.get("item"))
    operation = _as_mapping(item.get("operation"))
    if is_likelihood:
        reqs = operation.get("requests")
        req = _as_mapping(reqs[0]) if isinstance(reqs, list) and reqs else _as_mapping(operation.get("request"))
        ctx = req.get("context") if req.get("context") is not None else sample.get("prompt_text")
        msgs = [rollout_message(RolloutChatMessage(role="user", content=str(ctx)))] if ctx is not None else []
    else:
        msgs = _messages_from_sample(sample, stop_reason=stop_reason, usage=explicit_usage) if sample else []
    return [c] if (c := _single_conversation(attempt_id, rollout_id, msgs)) is not None else []


def convert_curated_attempt(
    attempt: Mapping[str, Any],
    *,
    attempt_id: str,
    protocol: Mapping[str, Any],
    sample: Mapping[str, Any],
    raw_blob: Mapping[str, Any],
    source_ordinal: int | None,
) -> tuple[RolloutAttempt, list[RolloutConversation]]:
    """Convert one legacy curated ``evaluation_attempts`` row + optional sample/blob into canonical rollout rows."""
    dataset, source_row, task_id = str(attempt["dataset"]), str(attempt["source_row"]), str(attempt["task_id"])
    trial, retry = int(attempt["trial"]), int(attempt["retry"])
    rid = f"{dataset}/{source_row}/{trial}/{retry}"
    item = _as_mapping(raw_blob.get("item"))
    operation = _as_mapping(item.get("operation"))
    raw_convs: list[Any] = raw_blob["conversations"] if isinstance(raw_blob.get("conversations"), list) else []
    raw_grade = raw_blob["grade"] if isinstance(raw_blob.get("grade"), Mapping) else None
    proto_op = protocol.get("operation")
    primary_metric = str(protocol["primary_metric"])

    is_likelihood = (
        ("scores" in raw_blob and "conversations" not in raw_blob)
        or proto_op in ("choice_likelihood", "continuation_likelihood")
        or sample.get("kind") == _KIND_MC
    )
    if is_likelihood:
        harness = "likelihood"
    elif operation.get("kind") == "agent_episode" or proto_op == "agent_episode":
        harness = str(_as_mapping(operation.get("harness")).get("kind") or "agent_episode")
    else:
        harness = "exact_chat"

    outcome_status = _coerce_outcome(attempt.get("outcome") or raw_blob.get("outcome"))
    raw_stop = attempt.get("stop_reason") if attempt.get("stop_reason") is not None else raw_blob.get("stop_reason")
    stop_reason = str(raw_stop) if raw_stop is not None else None
    explicit_usage = _token_usage(attempt.get("prompt_tokens"), attempt.get("completion_tokens"))

    conversations = _curated_conversations(
        attempt,
        attempt_id=attempt_id,
        rollout_id=rid,
        raw_blob=raw_blob,
        sample=sample,
        is_likelihood=is_likelihood,
        stop_reason=stop_reason,
        explicit_usage=explicit_usage,
    )

    metrics_dict = finite_metrics(sample.get("metrics"))
    if not metrics_dict and raw_grade is not None:
        g_detail = _as_mapping(raw_grade.get("detail"))
        if isinstance(g_detail.get("metrics"), Mapping):
            metrics_dict = finite_metrics(g_detail["metrics"])
        elif raw_grade.get("reward") is not None and len(protocol.get("metrics", ())) == 1:
            metrics_dict = finite_metrics({primary_metric: raw_grade["reward"]})

    choices: list[ScoredChoice] | None = None
    target_text = sample.get("target_text")
    if is_likelihood:
        gold = set(operation.get("gold") or ()) or (
            {int(sample["target_choice"])} if sample.get("target_choice") is not None else set()
        )
        if sample.get("choices") is not None:
            choices = _scored_choices(sample, gold)
        elif isinstance(operation.get("choices"), list):
            s_list: list[Any] = raw_blob["scores"] if isinstance(raw_blob.get("scores"), list) else []
            sel_idx = (
                max(range(len(s_list)), key=lambda i: s_list[i]["loglikelihood"])
                if outcome_status is Outcome.GRADED and s_list
                else None
            )
            choices = [
                ScoredChoice(
                    label=str(i),
                    text=str(txt),
                    loglikelihood=s_list[i].get("loglikelihood") if i < len(s_list) else None,
                    is_greedy=s_list[i].get("is_greedy") if i < len(s_list) else None,
                    is_target=i in gold,
                    is_selected=sel_idx == i,
                )
                for i, txt in enumerate(operation["choices"])
            ]
        if target_text is None and (cont := _as_mapping(operation.get("request")).get("continuation")) is not None:
            target_text = str(cont)

    grades = _curated_grades(
        attempt,
        protocol=protocol,
        sample=sample,
        raw_blob=raw_blob,
        raw_convs=raw_convs,
        raw_grade=raw_grade,
        metrics_dict=metrics_dict,
        outcome_status=outcome_status,
        is_likelihood=is_likelihood,
    )
    primary_score = metrics_dict.get(primary_metric, grades[0].score if grades else None)
    grade_passed = (
        None if not grades or grades[0].verdict is GradeVerdict.NOT_REPORTED else grades[0].verdict is GradeVerdict.PASS
    )
    raw_reused = raw_blob.get(REUSED_FROM_RUN) or next(
        (
            meta[REUSED_FROM_RUN]
            for conv in raw_convs
            for step in _as_mapping(conv).get("steps") or ()
            if REUSED_FROM_RUN in (meta := _as_mapping(_as_mapping(step).get("turn")).get("metadata") or {})
        ),
        None,
    )
    fallback_exc = (
        ("LikelihoodTransportError" if is_likelihood else "EvaluationError")
        if raw_blob.get("failure_evidence") is not None and outcome_status is Outcome.INFRA_ERROR
        else None
    )
    return (
        RolloutAttempt(
            schema_version=2,
            attempt_id=attempt_id,
            rollout_id=rid,
            phase="eval",
            evaluation=str(protocol["benchmark"]),
            evaluation_step=_EVAL_ONLY_STEP,
            group_id=f"{dataset}:{source_row}",
            repetition_index=trial,
            retry_index=retry,
            seed=attempt.get("seed"),
            task_id=task_id,
            native_uid=source_row,
            groups=_extract_groups(item, sample),
            harness=harness,
            input_row=TaskInputRow(
                uri=dataset,
                index=item.get("source_ordinal") if item.get("source_ordinal") is not None else source_ordinal,
                identity=source_row,
            ),
            sampling_json=rollout_json(raw_blob["options"]) if raw_blob.get("options") is not None else None,
            stop_reason=stop_reason,
            usage=explicit_usage or _usage_from_conversations(conversations),
            grades=grades,
            outcome=RolloutOutcome(
                status=outcome_status,
                reward=primary_score,
                reason=attempt.get("error") or (grades[0].reason if grades else None),
            ),
            passed=_protocol_primary_passed(protocol, primary_score, grade_passed),
            target_text=target_text,
            choices=choices,
            failure=_build_failure(
                raw_blob.get("failure"), diagnostics=raw_blob.get("failure_evidence"), fallback_exception=fallback_exc
            ),
            reused_from=rollout_json(raw_reused) if raw_reused is not None else None,
            metrics=[RolloutMetric(name=k, value=v) for k, v in metrics_dict.items()],
        ),
        conversations,
    )


def _curated_samples_map(
    view: RolloutView, tables: set[str], *, where: list[tuple[str, str, object]] | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    if LEGACY_SAMPLES_TABLE not in tables:
        return {}
    tbl = view.scan(LEGACY_SAMPLES_TABLE, where=where)
    if tbl is None:
        return {}
    samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in tbl.to_pylist(maps_as_pydicts="strict"):
        sample = {**strip_system_columns(row), "metrics": finite_metrics(row.get("metrics"))}
        samples_by_key[(str(sample.get(LEGACY_TRIAL_ID_COLUMN) or ""), str(sample["doc_id"]))] = sample
    return samples_by_key


def convert_curated_archive(
    view: RolloutView,
    *,
    upgraded_run: Mapping[str, Any] | None = None,
    selection_ordinal: Mapping[tuple[str, str], int | None] | None = None,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> tuple[list[RolloutAttempt], list[RolloutConversation]]:
    """Convert a legacy curated evaluation archive into canonical attempts and conversations."""
    if phase is not None and phase != "eval":
        return [], []
    if evaluation_step is not None and evaluation_step != _EVAL_ONLY_STEP:
        return [], []
    if policy_step is not None:
        return [], []
    tables = set(view.table_names())
    if LEGACY_ATTEMPTS_TABLE not in tables:
        return [], []
    if upgraded_run is None:
        raw_run = view.read_blob(EVALUATION_RUN_OBJECT)
        if raw_run is None:
            return [], []
        upgraded_run, _ = upgrade_run_doc(json.loads(raw_run))

    run_attempt_id = curated_run_attempt_id(upgraded_run)
    if attempt_id is not None and attempt_id != run_attempt_id:
        return [], []
    protocols = {
        entry["dataset"]: entry["protocol"]
        for entry in upgraded_run.get("datasets", ())
        if isinstance(entry, Mapping) and "dataset" in entry and "protocol" in entry
    }
    matching_rows: list[dict[str, Any]] = []
    for row in view.iter_rows(LEGACY_ATTEMPTS_TABLE):
        if row.get("phase") != "finished":
            continue
        dataset = str(row["dataset"])
        protocol = protocols.get(dataset)
        if protocol is None:
            continue
        if evaluation is not None and str(protocol["benchmark"]) != evaluation:
            continue
        row_task_id = str(row["task_id"])
        if task_id is not None and row_task_id != task_id:
            continue
        source_row = str(row["source_row"])
        if group_id is not None and f"{dataset}:{source_row}" != group_id:
            continue
        rid = f"{dataset}/{source_row}/{int(row['trial'])}/{int(row['retry'])}"
        if rollout_id is not None and rid != rollout_id:
            continue
        matching_rows.append(dict(row))
    if not matching_rows:
        return [], []

    if selection_ordinal is None:
        selection_ordinal = (
            {
                (str(r["dataset"]), str(r["source_row"])): r.get("source_ordinal")
                for r in view.iter_rows(EVALUATION_SELECTIONS_TABLE)
            }
            if EVALUATION_SELECTIONS_TABLE in tables
            else {}
        )
    sample_where: list[tuple[str, str, object]] | None = None
    if len(matching_rows) == 1:
        sample_where = [("doc_id", "==", str(matching_rows[0]["task_id"]))]
    samples_by_key = _curated_samples_map(view, tables, where=sample_where)
    blob_names = [str(row["result_blob"]) for row in matching_rows if row.get("result_blob")]
    blobs = view.read_blobs(blob_names) if blob_names else {}

    attempts: list[RolloutAttempt] = []
    conversations: list[RolloutConversation] = []
    for row in matching_rows:
        blob_name = row.get("result_blob")
        raw_bytes = blobs.get(str(blob_name)) if blob_name else None
        att, convs = convert_curated_attempt(
            row,
            attempt_id=run_attempt_id,
            protocol=protocols[str(row["dataset"])],
            sample=samples_by_key.get((f"{row['dataset']}/{row['trial']}/{row['retry']}", str(row["task_id"])), {}),
            raw_blob=json.loads(raw_bytes) if raw_bytes is not None else {},
            source_ordinal=selection_ordinal.get((str(row["dataset"]), str(row["source_row"]))),
        )
        attempts.append(att)
        conversations.extend(convs)
    return attempts, conversations


def _read_curated_conversations(
    view: RolloutView, *, attempt_id: str | None = None, rollout_id: str | None = None
) -> list[RolloutConversation]:
    """Decode only the matching curated attempt blob(s) when reading conversations."""
    tables = set(view.table_names())
    if LEGACY_ATTEMPTS_TABLE not in tables:
        return []
    raw_run = view.read_blob(EVALUATION_RUN_OBJECT)
    if raw_run is None:
        return []
    upgraded_run, _ = upgrade_run_doc(json.loads(raw_run))
    run_attempt_id = curated_run_attempt_id(upgraded_run)
    if attempt_id is not None and attempt_id != run_attempt_id:
        return []
    protocols = {
        entry["dataset"]: entry["protocol"]
        for entry in upgraded_run.get("datasets", ())
        if isinstance(entry, Mapping) and "dataset" in entry and "protocol" in entry
    }
    matching_rows: list[tuple[dict[str, Any], str]] = []
    for row in view.iter_rows(LEGACY_ATTEMPTS_TABLE):
        if row.get("phase") != "finished":
            continue
        dataset = str(row["dataset"])
        if dataset not in protocols:
            continue
        rid = f"{dataset}/{row['source_row']}/{int(row['trial'])}/{int(row['retry'])}"
        if rollout_id is not None and rid != rollout_id:
            continue
        matching_rows.append((dict(row), rid))
    if not matching_rows:
        return []

    blob_names = [str(row["result_blob"]) for row, _ in matching_rows if row.get("result_blob")]
    blobs = view.read_blobs(blob_names) if blob_names else {}
    decoded_blobs: list[Mapping[str, Any]] = [
        json.loads(blobs[str(row["result_blob"])]) if row.get("result_blob") and str(row["result_blob"]) in blobs else {}
        for row, _ in matching_rows
    ]
    needs_samples = any(not isinstance(raw_blob.get("conversations"), list) for raw_blob in decoded_blobs)
    samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if needs_samples:
        sample_where = [("doc_id", "==", str(matching_rows[0][0]["task_id"]))] if len(matching_rows) == 1 else None
        samples_by_key = _curated_samples_map(view, tables, where=sample_where)

    conversations: list[RolloutConversation] = []
    for (row, rid), raw_blob in zip(matching_rows, decoded_blobs, strict=True):
        protocol = protocols[str(row["dataset"])]
        sample = samples_by_key.get((f"{row['dataset']}/{row['trial']}/{row['retry']}", str(row["task_id"])), {})
        is_likelihood = (
            ("scores" in raw_blob and "conversations" not in raw_blob)
            or protocol.get("operation") in ("choice_likelihood", "continuation_likelihood")
            or sample.get("kind") == _KIND_MC
        )
        raw_stop = row.get("stop_reason") if row.get("stop_reason") is not None else raw_blob.get("stop_reason")
        stop_reason = str(raw_stop) if raw_stop is not None else None
        explicit_usage = _token_usage(row.get("prompt_tokens"), row.get("completion_tokens"))
        conversations.extend(
            _curated_conversations(
                row,
                attempt_id=run_attempt_id,
                rollout_id=rid,
                raw_blob=raw_blob,
                sample=sample,
                is_likelihood=is_likelihood,
                stop_reason=stop_reason,
                explicit_usage=explicit_usage,
            )
        )
    conversations.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
    return conversations


# --------------------------------------------------------------------------------------------------
# 2. Legacy lm-eval / Evalchemy / Harbor conversion
# --------------------------------------------------------------------------------------------------


def conversation_from_atif(
    trajectory: Mapping[str, Any], *, attempt_id: str, rollout_id: str
) -> tuple[RolloutConversation, RolloutTokenUsage | None]:
    """Convert an ATIF trajectory dict into a canonical ``RolloutConversation`` and aggregated token usage."""
    msgs: list[RolloutMessage] = []
    for step in trajectory.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        source, content = str(step.get("source") or "user"), step.get("message")
        if source not in ("agent", "assistant"):
            msgs.append(rollout_message(RolloutChatMessage(role=source, content=content)))
            continue
        tool_calls = tuple(
            ToolCall(
                id=str(c.get("tool_call_id") or c.get("id") or f"call-{i}"),
                name=str(c.get("function_name") or c.get("name") or ""),
                arguments=c.get("arguments") if c.get("arguments") is not None else {},
            )
            for i, c in enumerate(step.get("tool_calls") or ())
            if isinstance(c, Mapping)
        )
        m, ann = _as_mapping(step.get("metrics")), _as_mapping(step.get("annotations"))
        reasoning = str(step["reasoning_content"]) if step.get("reasoning_content") is not None else None
        gen = ModelGeneration(
            prompt_token_ids=list(m["prompt_token_ids"]) if m.get("prompt_token_ids") is not None else None,
            response_token_ids=list(m["completion_token_ids"]) if m.get("completion_token_ids") is not None else None,
            logprobs=list(m["logprobs"]) if m.get("logprobs") is not None else None,
            stop_reason=str(ann["stop_reason"]) if ann.get("stop_reason") else None,
            reasoning=reasoning,
            model=str(step["model_name"]) if step.get("model_name") is not None else None,
            cost_usd=float(m["cost_usd"]) if m.get("cost_usd") is not None else None,
            usage=_token_usage(m.get("prompt_tokens"), m.get("completion_tokens")),
        )
        msgs.append(
            rollout_message(
                RolloutChatMessage(
                    role="assistant", content=content, reasoning_content=reasoning, tool_calls=tool_calls or None
                ),
                gen,
            )
        )
        for obs in _as_mapping(step.get("observation")).get("results") or ():
            if isinstance(obs, Mapping):
                msgs.append(
                    rollout_message(
                        RolloutChatMessage(
                            role="tool",
                            content=obs.get("content"),
                            tool_call_id=str(obs["source_call_id"]) if obs.get("source_call_id") is not None else None,
                        )
                    )
                )
    conv = RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=msgs)
    usage = _usage_from_conversations([conv])
    if usage is None:
        final = _as_mapping(trajectory.get("final_metrics"))
        usage = _token_usage(final.get("total_prompt_tokens"), final.get("total_completion_tokens"))
    return conv, usage


def read_legacy_eval_samples(
    source_root: str,
    source_view: RolloutView | None,
    *,
    evaluation: str | None = None,
) -> tuple[list[tuple[dict[str, Any], str, str]], tuple[LegacySampleFile, ...]]:
    """Read legacy ``samples`` table rows or loose ``samples_*.parquet`` files."""

    def _trial_from_uri(s: Mapping[str, Any]) -> str:
        uri = s.get("trajectory_uri")
        if s.get("kind") != _KIND_AGENTIC or not uri or str(uri).startswith(_ARCHIVE_URI_PREFIX):
            return ""
        segs = urlsplit(str(uri)).path.split("/")
        if len(segs) >= 3 and segs[-2:] == ["agent", "trajectory.json"]:
            return segs[-3]
        return (
            segs[-1].removesuffix(".json")
            if len(segs) >= 2 and segs[-2] == "trajectories" and segs[-1].endswith(".json")
            else ""
        )

    def _unpack(raw_rows: Iterable[Mapping[str, Any]]) -> list[tuple[dict[str, Any], str, str]]:
        rows_out: list[tuple[dict[str, Any], str, str]] = []
        for raw in raw_rows:
            if evaluation is not None and str(raw.get("task")) != evaluation:
                continue
            sample = {**strip_system_columns(raw), "metrics": finite_metrics(raw.get("metrics"))}
            tid = str(sample.get(LEGACY_TRIAL_ID_COLUMN) or "") or _trial_from_uri(sample)
            flt = str(sample.get(LEGACY_FILTER_COLUMN) or _as_mapping(sample.get("grading")).get("filter") or "")
            rows_out.append((sample, tid, flt))
        return rows_out

    if (
        source_view is not None
        and not isinstance(source_view, LooseSamplesView)
        and LEGACY_SAMPLES_TABLE in set(source_view.table_names())
    ):
        where: list[tuple[str, str, object]] | None = [("task", "==", evaluation)] if evaluation is not None else None
        tbl = source_view.scan(LEGACY_SAMPLES_TABLE, where=where)
        return (_unpack(tbl.to_pylist(maps_as_pydicts="strict")) if tbl is not None else []), ()
    parquets = source_view.files if isinstance(source_view, LooseSamplesView) else legacy_sample_files(source_root)
    rows: list[tuple[dict[str, Any], str, str]] = []
    for item in parquets:
        with StoragePath(item.source).open("rb") as handle:
            rows.extend(_unpack(pq.read_table(handle).to_pylist()))
    return rows, parquets


def _grade_from_legacy_sample(sample: Mapping[str, Any], filter_name: str) -> RolloutGrade:
    g = _as_mapping(sample.get("grading")) if sample.get("grading") is not None else None
    g_metric, g_score = (g.get("metric"), g.get("score")) if g else (None, None)
    metrics = sample.get("metrics") or {}
    if g_score is None and metrics:
        g_score = metrics[g_metric] if g_metric and g_metric in metrics else next(iter(metrics.values()))
    passed = g["passed"] if (g and g.get("passed") is not None) else sample.get("correct")
    detail = g.get("detail") if g else None
    method = (
        str(g["method"])
        if g and g.get("method")
        else ("harbor:verifier" if sample.get("kind") == _KIND_AGENTIC else "lm-eval:default")
    )
    return _task_grade(
        Outcome.GRADED if (g_score is not None or passed is not None) else Outcome.UNAVAILABLE,
        g_score,
        passed,
        method=method,
        metric=g_metric,
        filter=(g.get("filter") if g and g.get("filter") else None) or (filter_name or None),
        extracted=sample.get("extracted"),
        detail_json=detail if (detail and detail != "{}") else None,
    )


def convert_legacy_eval_archive(
    source_root: str,
    source_view: RolloutView | None,
    *,
    harvest_artifacts: (
        Callable[[str, str | None, str, str, bytes | None], tuple[list[RolloutArtifact], dict[str, bytes]]] | None
    ) = None,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> tuple[list[RolloutAttempt], list[RolloutConversation], tuple[LegacySampleFile, ...], dict[str, bytes]]:
    """Convert legacy lm-eval / Evalchemy / Harbor samples into canonical rollout attempts and conversations."""
    src = str(StoragePath(source_root))
    legacy_attempt_id = f"legacy-{hashlib.sha256(src.encode()).hexdigest()[:16]}"
    if phase is not None and phase != "eval":
        return [], [], (), {}
    if evaluation_step is not None and evaluation_step != _EVAL_ONLY_STEP:
        return [], [], (), {}
    if policy_step is not None:
        return [], [], (), {}
    if attempt_id is not None and attempt_id != legacy_attempt_id:
        return [], [], (), {}

    source_rows, parquet_files = read_legacy_eval_samples(src, source_view, evaluation=evaluation)
    if not source_rows:
        return [], [], parquet_files, {}

    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    trials_by_doc: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sample, tid, flt in source_rows:
        task, doc_id = str(sample["task"]), str(sample["doc_id"])
        grouped[(task, doc_id, tid)][flt] = sample
        trials_by_doc[(task, doc_id)].add(tid)

    attempts: list[RolloutAttempt] = []
    conversations: list[RolloutConversation] = []
    all_blobs: dict[str, bytes] = {}

    for (task, doc_id, tid), by_filter in sorted(grouped.items()):
        if evaluation is not None and task != evaluation:
            continue
        if task_id is not None and doc_id != task_id:
            continue
        if group_id is not None and f"{task}:{doc_id}" != group_id:
            continue
        ordinals = {t: i for i, t in enumerate(sorted(trials_by_doc[(task, doc_id)]))}
        rep_index = int(tid) if tid.isdigit() else ordinals[tid]
        rid = f"{task}/{doc_id}/{tid}" if tid else f"{task}/{doc_id}/{rep_index}"
        if rollout_id is not None and rid != rollout_id:
            continue

        non_empty = sorted(f for f in by_filter if f)
        chosen = (
            (_primary_filter(non_empty) or non_empty[0]) if len(non_empty) > 1 else (non_empty[0] if non_empty else "")
        )
        ordered = [chosen, *(f for f in sorted(by_filter) if f != chosen)]
        rep = by_filter[chosen]

        grades = [_grade_from_legacy_sample(by_filter[f], f) for f in ordered]
        merged_metrics: dict[str, float] = {}
        for f in reversed(ordered):
            merged_metrics.update(finite_metrics(by_filter[f].get("metrics")))

        choices = (
            _scored_choices(rep, {int(rep["target_choice"])} if rep.get("target_choice") is not None else set())
            if rep.get("kind") == _KIND_MC and rep.get("choices") is not None
            else None
        )
        raw_traj: bytes | None = None
        usage: RolloutTokenUsage | None = None
        conv: RolloutConversation | None = None
        artifacts: list[RolloutArtifact] = []
        if rep.get("kind") == _KIND_AGENTIC:
            if traj_uri := rep.get("trajectory_uri"):
                if traj_uri.startswith(_ARCHIVE_URI_PREFIX) and source_view is not None:
                    raw_traj = source_view.resolve(traj_uri)
                elif not traj_uri.startswith(_ARCHIVE_URI_PREFIX):
                    try:
                        raw_traj = StoragePath(traj_uri).read_bytes()
                    except FileNotFoundError:
                        logger.warning("legacy trajectory missing while reading: %s", traj_uri)
                if raw_traj is not None and isinstance(doc := _loads_json(raw_traj.decode(errors="replace")), Mapping):
                    conv, usage = conversation_from_atif(doc, attempt_id=legacy_attempt_id, rollout_id=rid)
            if harvest_artifacts is not None:
                artifacts, item_blobs = harvest_artifacts(
                    tid, rep.get("trajectory_uri"), legacy_attempt_id, rid, raw_traj
                )
                all_blobs.update(item_blobs)
        else:
            conv = _single_conversation(legacy_attempt_id, rid, _messages_from_sample(rep))

        primary = grades[0]
        passed = rep.get("correct")
        if passed is None and primary.verdict is not GradeVerdict.NOT_REPORTED:
            passed = primary.verdict is GradeVerdict.PASS

        attempts.append(
            RolloutAttempt(
                schema_version=2,
                attempt_id=legacy_attempt_id,
                rollout_id=rid,
                phase="eval",
                evaluation=task,
                evaluation_step=_EVAL_ONLY_STEP,
                group_id=f"{task}:{doc_id}",
                repetition_index=rep_index,
                retry_index=0,
                task_id=doc_id,
                native_uid=doc_id,
                groups=_extract_groups({}, rep),
                harness="harbor" if rep.get("kind") == _KIND_AGENTIC else "lm-eval",
                input_row=TaskInputRow(uri=src, identity=doc_id),
                usage=usage,
                grades=grades,
                outcome=RolloutOutcome(status=primary.status, reward=primary.score),
                passed=passed,
                target_text=rep.get("target_text"),
                choices=choices,
                artifacts=artifacts,
                metrics=[RolloutMetric(name=k, value=v) for k, v in merged_metrics.items()],
            )
        )
        if conv is not None:
            conversations.append(conv)

    return attempts, conversations, parquet_files, all_blobs


# --------------------------------------------------------------------------------------------------
# 3. Legacy RL run-records conversion
# --------------------------------------------------------------------------------------------------


def normalize_eval_task_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a legacy RL ``evaluations`` row into canonical strata and outcomes."""
    data = strip_system_columns(raw)
    legacy_agentic = data.pop("legacy_agentic", None)
    if legacy_agentic is None and isinstance(data.get("agentic"), bool):
        legacy_agentic = data.pop("agentic")
    strata_raw = dict(data.get("strata") or {})
    if isinstance(legacy_agentic, bool) and not strata_raw.get("agentic"):
        strata_raw["agentic"] = legacy_agentic
    data["strata"] = TaskStrata.model_validate(strata_raw)
    if isinstance(data.get("outcome"), str):
        data["outcome"] = _LEGACY_STATUS_MAP.get(data["outcome"], data["outcome"])
    data["answers"] = [
        {
            **ans,
            **{
                k: _LEGACY_STATUS_MAP.get(ans[k], ans[k])
                for k in ("verification_status", "outcome")
                if isinstance(ans.get(k), str)
            },
        }
        for ans in data.get("answers") or ()
        if isinstance(ans, Mapping)
    ]
    return data


def _conversation_from_rl_traces(
    traces: Sequence[Mapping[str, Any]], *, attempt_id: str, rollout_id: str, usage: RolloutTokenUsage | None
) -> RolloutConversation | None:
    if not traces:
        return None
    if (tw := next((t for t in reversed(traces) if t.get("messages_json")), None)) is not None:
        raw_msgs = _loads_json(tw["messages_json"])
        if isinstance(raw_msgs, list) and raw_msgs:
            last_asst = max(
                (i for i, m in enumerate(raw_msgs) if isinstance(m, Mapping) and m.get("role") == "assistant"),
                default=-1,
            )
            gen = ModelGeneration(
                prompt_token_ids=tw.get("prompt_token_ids"),
                response_token_ids=tw.get("response_token_ids"),
                stop_reason=tw.get("stop_reason"),
                usage=usage,
            )
            msgs = [
                rollout_message_from_dict(m, gen if i == last_asst else None)
                for i, m in enumerate(raw_msgs)
                if isinstance(m, Mapping)
            ]
            if (conv := _single_conversation(attempt_id, rollout_id, msgs)) is not None:
                return conv
    msgs = []
    for t in traces:
        if t.get("input_prompt") is not None:
            msgs.append(rollout_message(RolloutChatMessage(role="user", content=t["input_prompt"])))
        if t.get("output_response") is not None:
            p_ids, r_ids = t.get("prompt_token_ids"), t.get("response_token_ids")
            t_usage = (
                _token_usage(len(p_ids or ()), len(r_ids or ())) if (p_ids is not None or r_ids is not None) else usage
            )
            msgs.append(
                rollout_message(
                    RolloutChatMessage(role="assistant", content=t["output_response"]),
                    ModelGeneration(
                        prompt_token_ids=p_ids, response_token_ids=r_ids, stop_reason=t.get("stop_reason"), usage=t_usage
                    ),
                )
            )
    return _single_conversation(attempt_id, rollout_id, msgs)


def _convert_rl_eval_answer(
    task_row: Mapping[str, Any], answer: Mapping[str, Any], traces: Sequence[Mapping[str, Any]]
) -> tuple[RolloutAttempt, RolloutConversation | None]:
    last: Mapping[str, Any] = traces[-1] if traces else {}
    aid, ev, step, tid = (
        str(task_row["attempt_id"]),
        str(task_row["evaluation"]),
        int(task_row["step"]),
        str(task_row["task_id"]),
    )
    ordinal = int(answer["ordinal"])
    rid = answer.get("rollout_id") or f"eval/{ev}/{step}/{tid}/{ordinal}"

    verif = _as_mapping(last.get("verification"))
    status = (
        _coerce_outcome(answer["verification_status"])
        if answer.get("verification_status") is not None
        else (_coerce_outcome(verif.get("status")) if last.get("verification") is not None else Outcome.UNAVAILABLE)
    )
    p_tok = len(last["prompt_token_ids"]) if last.get("prompt_token_ids") is not None else 0
    c_tok = answer.get("response_token_count")
    if c_tok is None and last.get("response_token_ids") is not None:
        c_tok = len(last["response_token_ids"])
    usage = RolloutTokenUsage(prompt_tokens=p_tok, completion_tokens=int(c_tok)) if c_tok is not None else None

    raw_s, s_min, s_max, v_score = (
        answer.get("raw_verifier_score"),
        answer.get("score_min"),
        answer.get("score_max"),
        answer.get("verifier_score"),
    )
    use_raw = (
        raw_s is not None
        and s_min is not None
        and s_max is not None
        and s_max > s_min
        and (v_score is None or _scores_close((raw_s - s_min) / (s_max - s_min), v_score))
    )
    grade = _task_grade(
        status,
        raw_s if use_raw else v_score,
        answer.get("passed"),
        score_min=s_min if use_raw else None,
        score_max=s_max if use_raw else None,
        reason=verif.get("reason"),
    )
    attempt = RolloutAttempt(
        schema_version=2,
        attempt_id=aid,
        rollout_id=rid,
        phase="eval",
        evaluation=ev,
        evaluation_step=step,
        group_id=f"{ev}:{tid}",
        repetition_index=ordinal,
        retry_index=0,
        task_id=tid,
        native_uid=str(answer["native_uid"]),
        data_source=task_row.get("data_source"),
        task_identity=TaskEvaluationIdentity(
            panel_name=task_row.get("panel_name"),
            panel_version=task_row.get("panel_version"),
            strata=task_row["strata"],
            task_digest=task_row.get("task_digest"),
        ),
        harness=(
            str(last["env_class"]) if last.get("env_class") else ("agentic" if task_row["strata"].agentic else "rl_eval")
        ),
        stop_reason=last.get("stop_reason"),
        usage=usage,
        grades=[grade],
        outcome=RolloutOutcome(
            status=status,
            reward=v_score if v_score is not None else answer.get("optimization_reward"),
            reason=grade.reason or answer.get("error_type"),
        ),
        passed=answer.get("passed"),
        failure=_build_failure(
            last.get("failure"), fallback_exception=answer.get("error_type") or last.get("exception_type")
        ),
        error_treatment=answer.get("error_treatment") or last.get("error_treatment"),
    )
    return attempt, _conversation_from_rl_traces(traces, attempt_id=aid, rollout_id=rid, usage=usage)


def _upgrade_existing_rl_attempt(
    attempt: RolloutAttempt,
    conversations: Sequence[RolloutConversation],
    *,
    matched_eval: tuple[Mapping[str, Any], Mapping[str, Any]] | None,
    fallback_task: Mapping[str, Any] | None,
) -> RolloutAttempt:
    task_row = matched_eval[0] if matched_eval is not None else fallback_task
    ans = matched_eval[1] if matched_eval is not None else None
    updates: dict[str, Any] = {"schema_version": 2}
    if attempt.task_identity is None and task_row is not None:
        updates["task_identity"] = TaskEvaluationIdentity(
            panel_name=task_row.get("panel_name"),
            panel_version=task_row.get("panel_version"),
            strata=task_row["strata"],
            task_digest=task_row.get("task_digest"),
        )
    if attempt.data_source is None and task_row is not None and task_row.get("data_source") is not None:
        updates["data_source"] = task_row["data_source"]
    if attempt.usage is None:
        conv_usage = _usage_from_conversations(conversations)
        if ans is not None and ans.get("response_token_count") is not None:
            updates["usage"] = RolloutTokenUsage(
                prompt_tokens=conv_usage.prompt_tokens if conv_usage else 0,
                completion_tokens=int(ans["response_token_count"]),
            )
        elif conv_usage is not None:
            updates["usage"] = conv_usage
    if attempt.passed is None:
        if ans is not None:
            updates["passed"] = ans.get("passed")
        elif attempt.grades and attempt.grades[-1].verdict is not GradeVerdict.NOT_REPORTED:
            updates["passed"] = attempt.grades[-1].verdict is GradeVerdict.PASS
    if attempt.error_treatment is None and ans is not None and ans.get("error_treatment") is not None:
        updates["error_treatment"] = ans["error_treatment"]
    if attempt.failure is None and ans is not None and ans.get("error_type"):
        updates["failure"] = _build_failure(None, fallback_exception=str(ans["error_type"]))
    return attempt.model_copy(update=updates)


def _matches_attempt_filters(
    attempt: RolloutAttempt,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> bool:
    if attempt_id is not None and attempt.attempt_id != attempt_id:
        return False
    if group_id is not None and attempt.group_id != group_id:
        return False
    if phase is not None and attempt.phase != phase:
        return False
    if evaluation is not None and attempt.evaluation != evaluation:
        return False
    if evaluation_step is not None and attempt.evaluation_step != evaluation_step:
        return False
    if policy_step is not None and attempt.policy_step != policy_step:
        return False
    if task_id is not None and attempt.task_id != task_id:
        return False
    if rollout_id is not None and attempt.rollout_id != rollout_id:
        return False
    return True


def convert_rl_archive(
    view: RolloutView,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> tuple[list[RolloutAttempt], list[RolloutConversation], list[dict[str, Any]]]:
    """Convert legacy RL ``evaluations`` + ``evaluation_traces`` + v1 ``rollout_attempts`` into canonical v2 rows."""
    tables = set(view.table_names())
    eval_where: list[tuple[str, str, object]] = []
    if attempt_id is not None:
        eval_where.append(("attempt_id", "==", attempt_id))
    if task_id is not None:
        eval_where.append(("task_id", "==", task_id))
    eval_rows = (
        [normalize_eval_task_row(r) for r in view.iter_rows(LEGACY_EVALUATIONS_TABLE, where=eval_where or None)]
        if LEGACY_EVALUATIONS_TABLE in tables
        else []
    )

    traces_by_task: dict[tuple[str, str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    traces_by_uid: dict[tuple[str, str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    if phase != "train" and LEGACY_EVALUATION_TRACES_TABLE in tables:
        trace_where: list[tuple[str, str, object]] = []
        if attempt_id is not None:
            trace_where.append(("attempt_id", "==", attempt_id))
        if evaluation is not None:
            trace_where.append(("evaluation", "==", evaluation))
        if evaluation_step is not None:
            trace_where.append(("step", "==", evaluation_step))
        for raw_t in view.iter_rows(LEGACY_EVALUATION_TRACES_TABLE, where=trace_where or None):
            t = strip_system_columns(raw_t)
            if isinstance(v := t.get("verification"), Mapping):
                st = v.get("status")
                t["verification"] = {
                    **v,
                    "status": _LEGACY_STATUS_MAP.get(st, st) if isinstance(st, str) else st,
                    "reason": v.get("reason") if "reason" in v else v.get("error"),
                    "score": v.get("score") if "score" in v else v.get("reward"),
                }
            base = (t["attempt_id"], t["evaluation"], int(t["step"]))
            if t.get("task_id") is not None:
                traces_by_task[(*base, t["task_id"], int(t["ordinal"]))].append(t)
            traces_by_uid[(*base, t["native_uid"], int(t["ordinal"]))].append(t)
        for tl in (*traces_by_task.values(), *traces_by_uid.values()):
            tl.sort(key=lambda item: int(item["trace_index"]))

    eval_by_rid: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    eval_by_coords: dict[tuple[str, str, int, str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    task_by_id: dict[tuple[str, str], dict[str, Any]] = {}
    for tr in eval_rows:
        task_by_id[(tr["attempt_id"], tr["task_id"])] = tr
        for ans in tr["answers"]:
            if ans.get("rollout_id") is not None:
                eval_by_rid[(tr["attempt_id"], ans["rollout_id"])] = (tr, ans)
            eval_by_coords[(tr["attempt_id"], tr["evaluation"], int(tr["step"]), tr["task_id"], int(ans["ordinal"]))] = (
                tr,
                ans,
            )

    existing_convs: dict[tuple[str, str], list[RolloutConversation]] = defaultdict(list)
    if ROLLOUT_CONVERSATIONS_TABLE in tables:
        conv_where: list[tuple[str, str, object]] = []
        if attempt_id is not None:
            conv_where.append(("attempt_id", "==", attempt_id))
        for raw_c in view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=conv_where or None):
            c = RolloutConversation.model_validate(strip_system_columns(raw_c))
            existing_convs[(c.attempt_id, c.rollout_id)].append(c)
        for cs in existing_convs.values():
            cs.sort(key=lambda item: item.conversation_index)

    migrated_attempts: list[RolloutAttempt] = []
    migrated_convs: list[RolloutConversation] = []
    covered_rids: set[tuple[str, str]] = set()
    covered_coords: set[tuple[str, str, int, str, int]] = set()

    if ROLLOUT_ATTEMPTS_TABLE in tables:
        att_where: list[tuple[str, str, object]] = []
        for col, val in (
            ("attempt_id", attempt_id),
            ("group_id", group_id),
            ("phase", phase),
            ("evaluation", evaluation),
            ("evaluation_step", evaluation_step),
            ("policy_step", policy_step),
            ("task_id", task_id),
        ):
            if val is not None:
                att_where.append((col, "==", val))
        for raw_a in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=att_where or None):
            att = RolloutAttempt.model_validate(strip_system_columns(raw_a))
            convs = existing_convs.get((att.attempt_id, att.rollout_id), [])
            coords = (
                (att.attempt_id, att.evaluation, att.evaluation_step, att.task_id, att.repetition_index)
                if att.evaluation is not None and att.evaluation_step is not None
                else None
            )
            matched = eval_by_rid.get((att.attempt_id, att.rollout_id)) or (
                eval_by_coords.get(coords) if coords else None
            )
            upgraded = _upgrade_existing_rl_attempt(
                att, convs, matched_eval=matched, fallback_task=task_by_id.get((att.attempt_id, att.task_id))
            )
            covered_rids.add((upgraded.attempt_id, upgraded.rollout_id))
            if upgraded.phase == "eval" and coords is not None:
                covered_coords.add(coords)
            if _matches_attempt_filters(
                upgraded,
                attempt_id=attempt_id,
                group_id=group_id,
                phase=phase,
                evaluation=evaluation,
                evaluation_step=evaluation_step,
                policy_step=policy_step,
                task_id=task_id,
                rollout_id=rollout_id,
            ):
                migrated_attempts.append(upgraded)
                migrated_convs.extend(convs)

    if phase != "train" and policy_step is None:
        for tr in eval_rows:
            aid, ev, st, tid = tr["attempt_id"], tr["evaluation"], int(tr["step"]), tr["task_id"]
            if evaluation is not None and ev != evaluation:
                continue
            if evaluation_step is not None and st != evaluation_step:
                continue
            if group_id is not None and f"{ev}:{tid}" != group_id:
                continue
            for ans in tr["answers"]:
                ord_i = int(ans["ordinal"])
                coords = (aid, ev, st, tid, ord_i)
                if (
                    ans.get("rollout_id") is not None and (aid, ans["rollout_id"]) in covered_rids
                ) or coords in covered_coords:
                    continue
                rid = ans.get("rollout_id") or f"eval/{ev}/{st}/{tid}/{ord_i}"
                covered_rids.add((aid, rid))
                covered_coords.add(coords)
                if rollout_id is not None and rid != rollout_id:
                    continue
                traces = traces_by_task.get(coords) or traces_by_uid.get((aid, ev, st, ans["native_uid"], ord_i)) or ()
                att, conv = _convert_rl_eval_answer(tr, ans, traces)
                migrated_attempts.append(att)
                if conv is not None:
                    migrated_convs.append(conv)

    return migrated_attempts, migrated_convs, eval_rows


# --------------------------------------------------------------------------------------------------
# Filtered read entry points used by finestore.rl.rollouts
# --------------------------------------------------------------------------------------------------


def _passthrough_attempts(
    view: RolloutView,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> list[RolloutAttempt]:
    where: list[tuple[str, str, object]] = []
    for col, val in (
        ("attempt_id", attempt_id),
        ("group_id", group_id),
        ("phase", phase),
        ("evaluation", evaluation),
        ("evaluation_step", evaluation_step),
        ("policy_step", policy_step),
        ("task_id", task_id),
        ("rollout_id", rollout_id),
    ):
        if val is not None:
            where.append((col, "==", val))
    return [RolloutAttempt.model_validate(row) for row in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, where=where or None)]


def _passthrough_conversations(
    view: RolloutView, *, attempt_id: str | None = None, rollout_id: str | None = None
) -> list[RolloutConversation]:
    where: list[tuple[str, str, object]] = []
    if attempt_id is not None:
        where.append(("attempt_id", "==", attempt_id))
    if rollout_id is not None:
        where.append(("rollout_id", "==", rollout_id))
    return [
        RolloutConversation.model_validate(row)
        for row in view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE, where=where or None)
    ]


def read_legacy_attempts(
    view: RolloutView,
    *,
    attempt_id: str | None = None,
    group_id: str | None = None,
    phase: RolloutPhase | None = None,
    evaluation: str | None = None,
    evaluation_step: int | None = None,
    policy_step: int | None = None,
    task_id: str | None = None,
    rollout_id: str | None = None,
) -> list[RolloutAttempt]:
    """Read and convert legacy rollout attempts in memory without writing to storage."""
    _warn_legacy_read_once(view)
    if isinstance(view, LooseSamplesView):
        attempts, _, _, _ = convert_legacy_eval_archive(
            view.root,
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
            rollout_id=rollout_id,
        )
        return attempts

    tables = set(view.table_names())
    if tables & {LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE}:
        attempts, _, _ = convert_rl_archive(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
            rollout_id=rollout_id,
        )
        return attempts
    if LEGACY_ATTEMPTS_TABLE in tables or (
        ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(EVALUATION_RUN_OBJECT) is not None
    ):
        attempts, _ = convert_curated_archive(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
            rollout_id=rollout_id,
        )
        return attempts
    if LEGACY_SAMPLES_TABLE in tables and ROLLOUT_ATTEMPTS_TABLE not in tables:
        attempts, _, _, _ = convert_legacy_eval_archive(
            view.root,
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
            rollout_id=rollout_id,
        )
        return attempts
    if ROLLOUT_ATTEMPTS_TABLE in tables:
        return _passthrough_attempts(
            view,
            attempt_id=attempt_id,
            group_id=group_id,
            phase=phase,
            evaluation=evaluation,
            evaluation_step=evaluation_step,
            policy_step=policy_step,
            task_id=task_id,
            rollout_id=rollout_id,
        )
    return []


def read_legacy_conversations(
    view: RolloutView, *, attempt_id: str | None = None, rollout_id: str | None = None
) -> list[RolloutConversation]:
    """Read and convert legacy rollout conversations in memory without writing to storage."""
    _warn_legacy_read_once(view)
    if isinstance(view, LooseSamplesView):
        _, conversations, _, _ = convert_legacy_eval_archive(
            view.root, view, attempt_id=attempt_id, rollout_id=rollout_id
        )
        conversations.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
        return conversations

    tables = set(view.table_names())
    if tables & {LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE}:
        if rollout_id is not None and ROLLOUT_CONVERSATIONS_TABLE in tables:
            direct = _passthrough_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id)
            if direct:
                direct.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
                return direct
        _, conversations, _ = convert_rl_archive(view, attempt_id=attempt_id, rollout_id=rollout_id)
        conversations.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
        return conversations
    if LEGACY_ATTEMPTS_TABLE in tables or (
        ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(EVALUATION_RUN_OBJECT) is not None
    ):
        return _read_curated_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id)
    if LEGACY_SAMPLES_TABLE in tables and ROLLOUT_ATTEMPTS_TABLE not in tables:
        _, conversations, _, _ = convert_legacy_eval_archive(
            view.root, view, attempt_id=attempt_id, rollout_id=rollout_id
        )
        conversations.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
        return conversations
    if ROLLOUT_CONVERSATIONS_TABLE in tables:
        direct = _passthrough_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id)
        direct.sort(key=lambda item: (item.attempt_id, item.rollout_id, item.conversation_index))
        return direct
    return []


def legacy_rollout_evaluations(view: RolloutView) -> tuple[int, tuple[str, ...]]:
    """Return ``(shard_count, sorted_unique_evaluations)`` for unmigrated legacy storage."""
    _warn_legacy_read_once(view)
    if isinstance(view, LooseSamplesView):
        tasks: set[str] = set()
        for item in view.files:
            with StoragePath(item.source).open("rb") as handle:
                pf = pq.ParquetFile(handle)
                if "task" in pf.schema_arrow.names:
                    tbl = pf.read(columns=["task"])
                    tasks.update(str(v) for v in tbl.column("task").to_pylist() if v is not None)
        return len(view.files), tuple(sorted(tasks))

    tables = set(view.table_names())
    if tables & {LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE}:
        shard_count = len(view.list_shards(LEGACY_EVALUATIONS_TABLE)) + len(view.list_shards(ROLLOUT_ATTEMPTS_TABLE))
        evals: set[str] = set()
        if LEGACY_EVALUATIONS_TABLE in tables:
            tbl = view.scan(LEGACY_EVALUATIONS_TABLE, columns=["evaluation"])
            if tbl is not None and tbl.num_rows:
                evals.update(str(v) for v in tbl.column("evaluation").to_pylist() if v is not None)
        if ROLLOUT_ATTEMPTS_TABLE in tables:
            tbl = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=["evaluation"])
            if tbl is not None and tbl.num_rows:
                evals.update(str(v) for v in tbl.column("evaluation").to_pylist() if v is not None)
        return shard_count, tuple(sorted(evals))

    if LEGACY_ATTEMPTS_TABLE in tables or (
        ROLLOUT_ATTEMPTS_TABLE not in tables and view.blob_metadata(EVALUATION_RUN_OBJECT) is not None
    ):
        if LEGACY_ATTEMPTS_TABLE not in tables:
            return 0, ()
        shard_count = len(view.list_shards(LEGACY_ATTEMPTS_TABLE))
        if not shard_count:
            return 0, ()
        raw_run = view.read_blob(EVALUATION_RUN_OBJECT)
        if raw_run is None:
            return shard_count, ()
        run_doc = json.loads(raw_run)
        dataset_to_benchmark = {
            str(entry["dataset"]): str(entry["protocol"]["benchmark"])
            for entry in run_doc.get("datasets", ())
            if isinstance(entry, Mapping)
            and "dataset" in entry
            and isinstance(entry.get("protocol"), Mapping)
            and "benchmark" in entry["protocol"]
        }
        tbl = view.scan(LEGACY_ATTEMPTS_TABLE, columns=["dataset", "phase"])
        benchmarks: set[str] = set()
        if tbl is not None and tbl.num_rows:
            for ds, ph in zip(tbl.column("dataset").to_pylist(), tbl.column("phase").to_pylist(), strict=True):
                if ph == "finished" and str(ds) in dataset_to_benchmark:
                    benchmarks.add(dataset_to_benchmark[str(ds)])
        return shard_count, tuple(sorted(benchmarks))

    if LEGACY_SAMPLES_TABLE in tables and ROLLOUT_ATTEMPTS_TABLE not in tables:
        shard_count = len(view.list_shards(LEGACY_SAMPLES_TABLE))
        if not shard_count:
            return 0, ()
        tbl = view.scan(LEGACY_SAMPLES_TABLE, columns=["task"])
        sample_tasks = (
            tuple(sorted({str(v) for v in tbl.column("task").to_pylist() if v is not None}))
            if tbl is not None and tbl.num_rows and "task" in tbl.column_names
            else ()
        )
        return shard_count, sample_tasks

    if ROLLOUT_ATTEMPTS_TABLE in tables:
        shard_count = len(view.list_shards(ROLLOUT_ATTEMPTS_TABLE))
        if not shard_count:
            return 0, ()
        tbl = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=["evaluation"])
        canonical_tasks = (
            tuple(sorted({str(v) for v in tbl.column("evaluation").to_pylist() if v is not None}))
            if tbl is not None and tbl.num_rows
            else ()
        )
        return shard_count, canonical_tasks

    return 0, ()
