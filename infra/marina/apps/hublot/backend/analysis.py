# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hublot Analysis endpoints over the selected immutable archive view."""

import json
import os
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from hashlib import blake2b
from math import isfinite
from pathlib import Path
from statistics import fmean
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE
from finestore.rl.run_records import METRICS_TABLE, read_attempts
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from .analysis_findings import summarize_findings
from .analysis_funnel import (
    CellKey,
    Stage,
    StageCell,
    StageOutcome,
    low_coverage_steps,
    stage_cells,
    stage_outcome,
    summarize_funnel,
)
from .analysis_records import (
    FATE_TABLE,
    PRODUCER,
    TRACE_TABLE,
    UPDATE_TABLE,
    RolloutFate,
    Timeout,
    TokenTraceRow,
    UpdateHealth,
    canonical_source,
    legacy_fates,
    literal_numbers,
    token_page,
)
from .analysis_stats import (
    Selection,
    StopGroup,
    UpdateHealthPoint,
    bins_by_step,
    counts_by_step,
    group_value,
    slice_rows,
    stop_chart,
    stop_group,
    stop_matrix,
    stops_by_step,
    with_robust_grad,
)
from .queries import NAMESPACE, Execution
from .rollouts import RunLookup, _conversation_counts, _summary_rows

_ROW_LIMIT = 50_000
_REFRESH_SECONDS = 60
_RESPONSE_FORMAT = 5
_MISMATCH = "policy/mismatch/"
_TOKEN_AGE = "async/staleness_tokens_"
_MISMATCH_FIELDS = {
    "log_ratio_abs_p50",
    "log_ratio_abs_p99",
    "log_ratio_abs_max",
    "frac_outside_0_5_2",
    "ess_fraction",
    "kl_k1",
}
_ARCHIVE_TIMING = {
    Timeout.ATTEMPT: "timing/attempt",
    Timeout.TOTAL_TURN: "timing/conversation",
    Timeout.SANDBOX_START: "timing/setup",
    Timeout.GRADER: "timing/grading",
}
_SESSION_LIMIT = {
    Timeout.ATTEMPT: "attempt_timeout",
    Timeout.TOTAL_TURN: "total_turn_timeout",
    Timeout.MODEL_TURN: "model_turn_timeout",
    Timeout.TOOL_TURN: "tool_turn_timeout",
    Timeout.GRADER: "verifier_timeout",
}
_HEALTH_METRICS = {
    "policy/raw_grad_norm": "raw_grad_norm",
    "policy/final_loss": "loss",
    "policy/policy_entropy": "entropy",
    "policy/ppo_clip_ratio_low": "clip_low_fraction",
    "policy/ppo_clip_ratio_high": "clip_high_fraction",
    "policy/correction/truncated_fraction": "tis_truncated_fraction",
    "policy/loss_tokens": "trained_loss_tokens",
    "policy/grad_clip_threshold": "grad_clip_threshold",
    "policy/grad_clipped": "grad_clipped",
    "policy/trained_rollouts": "trained_rollouts",
}
_GROUP_EVENTS = (
    "rollout_group_disposition",
    "rollout_rejected_trajectory",
    "consumed_staleness",
    "training_metric_value",
)
_LEGACY_COLUMNS = (
    "attempt_id",
    "rollout_id",
    "run_id",
    "group_id",
    "native_uid",
    "task_id",
    "policy_step",
    "repetition_index",
    "retry_index",
    "finished_at_ms",
    "stop_reason",
    "input_row",
    "outcome",
    "failure",
    "grades",
    "metrics",
)


@dataclass
class Dataset:
    rows: tuple[RolloutFate, ...]
    updates: list[UpdateHealthPoint]
    metrics: list[dict]
    lag_events: list[dict]
    commit_id: str | None
    trace_available: bool
    view: ReadView | None
    provenance: list[str]
    captured_at: str | None
    notes: list[str]
    revision: str = ""
    window: tuple[int, int] | None = None
    boundaries: tuple[int, ...] = ()
    waits: tuple[dict, ...] = ()
    live_attempt: str | None = None
    recipe_tis_cap: float | None = None
    source_aliases: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.source_aliases = {
            source: canonical
            for row in self.rows
            if (source := row.source) is not None and (canonical := canonical_source(source)) != source
        }
        if self.source_aliases:
            self.rows = tuple(
                (
                    row.model_copy(update={"source": self.source_aliases[row.source]})
                    if row.source is not None and row.source in self.source_aliases
                    else row
                )
                for row in self.rows
            )

    @cached_property
    def live_edge(self) -> tuple[str, int] | None:
        if self.live_attempt is not None:
            steps = [event["step"] for event in self.lag_events if event.get("attempt_id") == self.live_attempt]
            if steps:
                return self.live_attempt, max(steps)
        return None

    @cached_property
    def timestamps(self) -> dict[tuple[str | None, int | None], int]:
        return {
            (row["attempt_id"], row["step"]): row["timestamp_ms"]
            for row in self.metrics
            if row["timestamp_ms"] is not None
        }

    @cached_property
    def rollout_index(self) -> dict[tuple[str, str], RolloutFate]:
        return {(row.attempt_id, row.rollout_id): row for row in self.rows}

    @cached_property
    def stage_outcomes(self) -> dict[tuple[str, str], StageOutcome]:
        return {key: stage_outcome(row, self.live_edge) for key, row in self.rollout_index.items()}

    @cached_property
    def by_outcome(self) -> dict[StageOutcome, list[RolloutFate]]:
        result = defaultdict(list)
        for key, outcome in self.stage_outcomes.items():
            result[outcome].append(self.rollout_index[key])
        return result

    @cached_property
    def run_stage_rates(self) -> dict[Stage, float]:
        counts = Counter(
            outcome.stage
            for outcome in self.stage_outcomes.values()
            if outcome.stage is not Stage.TRAINED and not outcome.missing_record
        )
        return {stage: count / len(self.rows) for stage, count in counts.items()}

    @cached_property
    def rows_by_scope(self) -> dict[str, dict[str | None, list[RolloutFate]]]:
        sources, families = defaultdict(list), defaultdict(list)
        for row in self.rows:
            sources[row.source].append(row)
            families[row.family].append(row)
        return {"source": sources, "family": families}

    @cached_property
    def dimensions(self) -> dict:
        steps = [row.step for row in self.updates] + [row.step for row in self.rows if row.step is not None]
        return {
            "available_steps": [min(steps), max(steps)] if steps else None,
            "sources": sorted(source for source in self.rows_by_scope["source"] if source),
            "source_aliases": self.source_aliases,
            "families": sorted(family for family in self.rows_by_scope["family"] if family),
        }

    @cached_property
    def rollouts_for(self):
        @lru_cache(maxsize=12)
        def select(first, last, start, end, source, family, consumed=False):
            if not consumed and (first, last, start, end, source, family) == (None,) * 6:
                return self.rows
            candidates = self.rows
            if source is not None:
                candidates = self.rows_by_scope["source"].get(source, ())
            if family is not None:
                family_rows = self.rows_by_scope["family"].get(family, ())
                if len(family_rows) < len(candidates):
                    candidates = family_rows
            if not consumed and (first, last, start, end) == (None,) * 4 and (source is None or family is None):
                return tuple(candidates)
            selected = Selection(first=first, last=last, start_ms=start, end_ms=end, source=source, family=family)
            return tuple(row for row in candidates if selected.includes_rollout(row, self.timestamps, consumed=consumed))

        return select

    @cached_property
    def cells(self) -> dict[CellKey, StageCell]:
        return stage_cells(self.rows, self.stage_outcomes)

    def selected_cells(self, selection: Selection) -> dict[CellKey, StageCell]:
        if selection.start_ms is not None or selection.end_ms is not None:
            return stage_cells(self.selected_rows(selection), self.stage_outcomes)
        return {
            key: cell
            for key, cell in self.cells.items()
            if (selection.source is None or selection.source == key.source)
            and (selection.family is None or selection.family == key.family)
            and selection.includes_step(key.step, None)
        }

    def selected_rows(self, selection: Selection, *, consumed: bool = False) -> tuple[RolloutFate, ...]:
        return self.rollouts_for(
            selection.first,
            selection.last,
            selection.start_ms,
            selection.end_ms,
            selection.source,
            selection.family,
            consumed,
        )

    @cached_property
    def summaries(self):
        return lru_cache(maxsize=16)(self._summary)

    def classify(self, row: RolloutFate) -> tuple[str, str]:
        outcome = self.stage_outcomes[row.attempt_id, row.rollout_id]
        return (Stage.UNKNOWN if outcome.missing_record else outcome.stage, outcome.reason)

    @cached_property
    def slices_for(self):
        @lru_cache(maxsize=16)
        def select(selection: Selection, offset: int, limit: int):
            stages = None
            if selection.group_by in self.rows_by_scope and selection.start_ms is None and selection.end_ms is None:
                stages = defaultdict(Counter)
                for key, cell in self.selected_cells(selection).items():
                    outcome = key.outcome
                    stage = Stage.UNKNOWN if outcome.missing_record else outcome.stage
                    stages[getattr(key, selection.group_by)][stage] += cell.cost.rollouts
            return slice_rows(
                self.selected_rows(selection), selection, self.classify, stages=stages, offset=offset, limit=limit
            )

        return select

    @cached_property
    def stops_for(self):
        @lru_cache(maxsize=12)
        def aggregate(selection: Selection):
            rows = self.selected_rows(selection)
            timeouts = stops_by_step(rows)
            limits = {(row["source"], row["timeout"], row["limit"]) for row in timeouts if row["limit"] is not None}
            return timeouts, stop_matrix(rows), counts_by_step(rows), limits

        return aggregate

    @cached_property
    def matched_rollouts(self):
        @lru_cache(maxsize=12)
        def select(query: DrillQuery) -> tuple[list[RolloutFate], list[dict], list[dict]]:
            if query.loss_stage is not None or query.loss_reasons or query.missing_record is not None:
                reasons = set(query.loss_reasons.split(",")) if query.loss_reasons else set()
                rows = [
                    row
                    for outcome, group in self.by_outcome.items()
                    if (query.loss_stage is None or outcome.stage == query.loss_stage)
                    and (not reasons or outcome.reason in reasons)
                    and (query.missing_record is None or outcome.missing_record == query.missing_record)
                    for row in group
                    if query.includes_rollout(row, self.timestamps, consumed=query.consumed)
                    and query.matches(row, outcome.reason)
                ]
                rows.sort(key=lambda row: self.rollout_order[row.attempt_id, row.rollout_id])
            else:
                rows = [
                    row
                    for row in self.selected_rows(query, consumed=query.consumed)
                    if query.matches(
                        row,
                        (
                            self.stage_outcomes[row.attempt_id, row.rollout_id].reason
                            if query.group_by == "reason"
                            else None
                        ),
                    )
                ]
            groups = defaultdict(set)
            if query.consumed:
                for row in rows:
                    if row.group_id is not None:
                        groups[row.family].add((row.attempt_id, row.group_id))
            sources = Counter(row.source for row in rows) if query.pivot == "source" else Counter()
            return (
                rows,
                [{"source": name, "count": count} for name, count in sources.most_common()],
                [
                    {"family": family, "groups": len(group)}
                    for family, group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0] or ""))
                ],
            )

        return select

    @cached_property
    def rollout_order(self) -> dict[tuple[str, str], int]:
        return {key: index for index, key in enumerate(self.rollout_index)}

    @cached_property
    def trainer_signals(self) -> dict:
        preferred = {row.step: row.attempt_id for row in self.updates}
        mismatch = defaultdict(list)
        token_age = defaultdict(list)
        caps = {row.tis_cap for row in self.rows if row.tis_cap is not None}
        unit_ratios = []
        for point in self.metrics:
            step = point["step"]
            if step not in preferred or point["attempt_id"] != preferred[step]:
                continue
            values = point["values"]
            for key, value in values.items():
                if key.startswith(_MISMATCH):
                    mismatch[key.removeprefix(_MISMATCH)].append((step, value))
                elif key.startswith(_TOKEN_AGE):
                    token_age[key.removeprefix(_TOKEN_AGE)].append((step, value))
            if values.get("policy/correction/tis_cap") is not None:
                caps.add(values["policy/correction/tis_cap"])
            if (
                values.get("policy/policy_update_steps") is not None
                and values.get("policy/ppo_ratio_exact_unit_fraction") is not None
            ):
                unit_ratios.append(_unit_ppo_ratio(values))
        lag = Counter()
        for event in self.lag_events:
            step = event["step"]
            attempt = event.get("attempt_id")
            if preferred.get(step, attempt) == attempt:
                lag[step, event["lag"]] += event["groups"]
        rollout_lag = Counter()
        if not lag:
            for cell in self.cells.values():
                rollout_lag.update(cell.lag)
        return {
            "lag_events": [
                {"step": step, "lag": distance, "count": count}
                for (step, distance), count in sorted((lag or rollout_lag).items())
            ],
            "lag_unit": "groups" if lag else "rollouts",
            "tis_caps": sorted(caps),
            "recipe_tis_cap": self.recipe_tis_cap,
            "token_age": token_age,
            "mismatch": mismatch,
            "unit_ppo_ratio": bool(unit_ratios) and all(unit_ratios),
            "updates": [row.model_dump() for row in self.updates],
        }

    @cached_property
    def trainer_report(self) -> str:
        return _compact_json(self.trainer_signals | {"lag_low_coverage_steps": low_coverage_steps(self.cells)})

    @cached_property
    def policy_health(self) -> dict:
        token_age = self.trainer_signals["token_age"]
        means = [value for _, value in token_age.get("mean", ()) if value is not None and isfinite(value)]
        maxima = [value for _, value in token_age.get("max", ()) if value is not None and isfinite(value)]
        pooled = {
            metric: dict(self.trainer_signals["mismatch"].get(f"pooled/{metric}", ()))
            for metric in ("kl_k1", "ess_fraction")
        }
        step = max((step for points in pooled.values() for step in points), default=None)
        return {
            "token_age_mean": fmean(means) if means else None,
            "token_age_max": max(maxima, default=None),
            "mismatch_step": step,
            **{metric: points.get(step) for metric, points in pooled.items()},
        }

    def _summary(self, selection: Selection) -> str:
        cells = self.selected_cells(selection)
        funnel = summarize_funnel(cells)
        findings = summarize_findings(cells, funnel["steps"], self.boundaries, funnel["stops"].get("length", 0))
        steps = funnel["steps"]
        summary = {
            "commit_id": self.commit_id,
            "revision": self.revision,
            "window": self.window,
            "boundaries": self.boundaries,
            "waits": self.waits,
            "funnel": funnel,
            "findings": findings,
            "run_stage_rates": self.run_stage_rates,
            "missing_times": (
                sum(row.finished_at_ms is None for row in self.rows) if selection.start_ms is not None else 0
            ),
            "captured_at": self.captured_at,
            "selection_steps": [steps[0]["step"], steps[-1]["step"]] if steps else None,
            "provenance": self.provenance,
            "producer": PRODUCER,
            "notes": self.notes,
            "trace_available": self.trace_available,
            **self.dimensions,
            "coverage": {"rollouts": funnel["generated"][0], "classified": funnel["known"][0]},
            "scatter_available": any(cell.scatter for cell in self.cells.values()),
            "optimizer": self.trainer_signals["updates"],
            "policy_health": self.policy_health,
        }
        return _compact_json(summary)


def _event_where(execution: Execution, start: int, end: int, kinds: tuple[str, ...]) -> str:
    names = ", ".join(f"'{name}'" for name in kinds)
    return f"({execution.predicate}) AND timestamp_ms >= {start} AND timestamp_ms < {end} " f"AND name IN ({names})"


def _event_sql(execution: Execution, start: int, end: int, kinds: tuple[str, ...] = _GROUP_EVENTS) -> str:
    return f"""
SELECT name, timestamp_ms, seq, body_json, attributes_json, value
FROM "{NAMESPACE}"
WHERE {_event_where(execution, start, end, kinds)}
ORDER BY timestamp_ms, seq LIMIT {_ROW_LIMIT + 1}
"""


def _event_watermark(read_events: Callable, execution: Execution | None, bounds: tuple[int, int] | None) -> tuple:
    if execution is None or bounds is None:
        return ()
    query = f"""
SELECT max(timestamp_ms) AS latest, max(seq) AS sequence, count(*) AS records
FROM "{NAMESPACE}"
WHERE {_event_where(execution, *bounds, _GROUP_EVENTS)}
"""
    rows = read_events(query, 1)
    return tuple(rows[0].get(name) for name in ("latest", "sequence", "records")) if rows else ()


def _event_data(read_events: Callable, execution: Execution | None, bounds: tuple[int, int] | None) -> tuple[list, bool]:
    if execution is None or bounds is None:
        return [], False
    events = []
    limited = False
    for name in _GROUP_EVENTS:
        rows = read_events(_event_sql(execution, *bounds, (name,)), _ROW_LIMIT + 1)
        events.extend(rows[:_ROW_LIMIT])
        limited |= len(rows) > _ROW_LIMIT
    return events, limited


def _metric_allowed(name: str) -> bool:
    return (
        name in _HEALTH_METRICS
        or name
        in {
            "reward/zero_std_group_fraction",
            "loss/avg_final_rewards",
            "policy/correction/tis_cap",
            "policy/ppo_ratio_exact_unit_fraction",
            "policy/policy_update_steps",
        }
        or name in {_TOKEN_AGE + "mean", _TOKEN_AGE + "max", _TOKEN_AGE + "stamped"}
        or (name.startswith(_MISMATCH) and name.rsplit("/", 1)[-1] in _MISMATCH_FIELDS)
    )


def _unit_ppo_ratio(values: dict) -> bool:
    return values.get("policy/policy_update_steps") == 1 and values.get("policy/ppo_ratio_exact_unit_fraction") == 1


def _point(step: int, measurements: dict, timestamp: int | None, attempt: str | None) -> dict:
    return {
        "step": step,
        "timestamp_ms": timestamp,
        "attempt_id": attempt,
        "values": {name: value for name, value in measurements.items() if _metric_allowed(name)},
    }


def _wandb_metrics(snapshot: dict) -> list[dict]:
    result = []
    for attempt in snapshot.get("attempts", ()):
        for row in attempt["rows"]:
            step = row.get("trainer/global_step", row.get("policy/step"))
            if type(step) is int:
                timestamp = int(row["_timestamp"] * 1000) if "_timestamp" in row else None
                result.append(_point(step, row, timestamp, attempt["id"]))
    return result


def _native_metrics(view: ReadView, attempt_id: str | None) -> list[dict]:
    by_step = defaultdict(dict)
    where = [("attempt_id", "==", attempt_id)] if attempt_id is not None else None
    for row in view.iter_rows(METRICS_TABLE, where=where):
        if _metric_allowed(row["name"]):
            by_step[row["attempt_id"], row["step"]][row["name"]] = row["value"]
    return [_point(step, metrics, None, attempt) for (attempt, step), metrics in by_step.items()]


def _event_rows(events: list[dict], attempt_id: str | None = None) -> tuple[list[dict], dict, list[dict]]:
    points, dispositions, lag = [], {}, []
    rejected = {}
    for row in events:
        body = json.loads(row.get("body_json") or "{}")
        raw_attributes = row.get("attributes_json") or {}
        attributes = json.loads(raw_attributes) if isinstance(raw_attributes, str) else raw_attributes
        raw_step = attributes.get("step", body.get("step"))
        if raw_step is None or not str(raw_step).isdigit():
            continue
        step = int(raw_step)
        name = row["name"]
        if name in {"rollout_group_disposition", "rollout_rejected_trajectory"} and body.get("uid"):
            identity = (str(body["uid"]), body.get("rollout_policy_step"))
            # A repeated prompt UID can represent different leases across updates.
            candidate = {
                "uid": body["uid"],
                "step": step,
                "batch_id": body.get("batch_id"),
                "primary_rejection": body.get("primary_rejection"),
                "source": attributes.get("source", body.get("source")),
                "disposition": attributes.get("disposition"),
            }
            if name == "rollout_group_disposition":
                candidate.update(
                    trajectory_count=body.get("trajectory_count"),
                    masked_counts=json.loads(body.get("masked_reasons") or "{}"),
                )
                index = dispositions
            else:
                index = rejected
            existing = index.setdefault(identity, candidate)
            if existing != candidate:
                index[identity] = None
        elif name == "consumed_staleness" and body.get("staleness") is not None:
            lag.append(
                {
                    "step": step,
                    "lag": body["staleness"],
                    "groups": body.get("groups", 1),
                    "sequences": body.get("sequences"),
                    "response_tokens": body.get("response_tokens"),
                    "attempt_id": attempt_id,
                }
            )
        elif name == "training_metric_value":
            metric = attributes.get("name", attributes.get("metric", body.get("name", body.get("metric"))))
            value = body.get("value", row.get("value"))
            if isinstance(metric, str) and _metric_allowed(metric) and value is not None:
                points.append(_point(step, {metric: value}, row["timestamp_ms"], attempt_id))
    # Per-trajectory rejection events are emitted only after the group is rejected.
    return points, rejected | dispositions, lag


def _legacy_join(
    attempts: list[dict],
    dispositions: dict,
) -> tuple[RolloutFate, ...]:
    owners = defaultdict(set)
    for row in attempts:
        identity = row["attempt_id"], row["group_id"]
        lease = row.get("policy_step")
        for uid in (row["native_uid"], row["group_id"]):
            owners[uid, lease].add(identity)
    matches = {}
    for key, identities in owners.items():
        if len(identities) == 1 and (event := dispositions.get(key)) is not None:
            identity = next(iter(identities))
            existing = matches.setdefault(identity, event)
            if existing != event:
                matches[identity] = None
    return legacy_fates(attempts, {key: value for key, value in matches.items() if value is not None})


def _legacy_rows(view: ReadView, filters: list, attempt_id: str | None) -> list[dict]:
    attempts = list(
        view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, columns=_LEGACY_COLUMNS, where=[*filters, ("phase", "==", "train")])
    )
    by_rollout = {(row["attempt_id"], row["rollout_id"]): row for row in attempts}
    compact = _summary_rows(
        view, ROLLOUT_CONVERSATIONS_TABLE, ("messages",), _conversation_counts, attempt_id=attempt_id
    )
    if compact is not None:
        tokens = Counter()
        for row in compact.select(["attempt_id", "rollout_id", "generated_tokens"]).to_pylist():
            tokens[row["attempt_id"], row["rollout_id"]] += row["generated_tokens"]
        for key, count in tokens.items():
            if target := by_rollout.get(key):
                target["response_tokens"] = count
    return attempts


def _with_archive_timing(fate: RolloutFate, archive: dict, config: dict) -> RolloutFate:
    """Use the recorded duration for the deadline's scope and the stored session limits."""
    kind = fate.timeout_kind
    timing = {metric["name"]: metric["value"] for metric in archive.get("metrics") or ()}
    field = _SESSION_LIMIT.get(kind)
    limit = fate.timeout_limit_seconds
    if field is not None:
        sessions = (config.get("environment") or {}).get("task_sessions") or {}
        spec = sessions.get("task_spec") or {}
        dataset = (spec.get("by_dataset") or {}).get(fate.source) or {}
        family = ((spec.get("by_family") or {}).get(fate.family) or {}).get("session") or {}
        configured = dataset.get(field, family.get(field, (sessions.get("session") or {}).get(field)))
        if isinstance(configured, (int, float)) and not isinstance(configured, bool) and configured > 0:
            limit = configured
    return fate.model_copy(
        update={
            "elapsed_seconds": timing.get("timing/attempt", fate.elapsed_seconds),
            "timeout_elapsed_seconds": timing.get(_ARCHIVE_TIMING.get(kind), fate.timeout_elapsed_seconds),
            "timeout_limit_seconds": limit,
        }
    )


def _updates(
    points: list[dict], native: list[UpdateHealth], *, continuation: bool
) -> tuple[list[UpdateHealthPoint], list[dict]]:
    merged = {}
    for point in points:
        identity = point["attempt_id"], point["step"]
        previous = merged.get(identity)
        if previous is None:
            merged[identity] = point
        else:
            merged[identity] = point | {
                "timestamp_ms": point["timestamp_ms"] or previous["timestamp_ms"],
                "values": previous["values"] | point["values"],
            }
    recorded = {(row.attempt_id, row.step): row for row in native}
    chosen = {}
    for identity in sorted(set(merged) | set(recorded), key=lambda key: (key[1], key[0] or "")):
        attempt, step = identity
        point = merged.get(identity, _point(step, {}, None, attempt))
        if identity in recorded:
            row = recorded[identity].model_copy(update={"timestamp_ms": point["timestamp_ms"]})
        else:
            values = {field: point["values"][name] for name, field in _HEALTH_METRICS.items() if name in point["values"]}
            row = UpdateHealth.model_validate(
                {"step": step, "timestamp_ms": point["timestamp_ms"], "attempt_id": attempt} | values
            )
        previous = chosen.get(step)
        if previous is None or (row.timestamp_ms or -1, attempt or "") > (
            previous.timestamp_ms or -1,
            previous.attempt_id or "",
        ):
            chosen[step] = row
    ordered = [row for _, row in sorted(chosen.items())]
    if continuation:
        health = with_robust_grad(ordered)
    else:
        histories = defaultdict(list)
        for row in ordered:
            histories[row.attempt_id].append(row)
        health = sorted((row for rows in histories.values() for row in with_robust_grad(rows)), key=lambda row: row.step)
    return health, sorted(merged.values(), key=lambda point: point["step"])


def _load_dataset(view: ReadView | None, events: list[dict], snapshot: dict, attempt_id: str | None) -> Dataset:
    notes = list(snapshot.get("notes", ()))
    provenance = []
    points = []
    fates = ()
    updates = []
    traces = False
    finelog, dispositions, lag = _event_rows(events, attempt_id)
    if events:
        provenance.append("Finelog")
    if view is not None:
        points = _native_metrics(view, attempt_id)
        filters = [("attempt_id", "==", attempt_id)] if attempt_id is not None else None
        native_fates = list(view.iter_rows(FATE_TABLE, where=filters))
        archive_rows = {
            (row["attempt_id"], row["rollout_id"]): row
            for row in view.iter_rows(
                ROLLOUT_ATTEMPTS_TABLE,
                columns=("attempt_id", "rollout_id", "group_id", "finished_at_ms", "metrics"),
                where=[*(filters or ()), ("phase", "==", "train")],
            )
        }
        native_keys = {(row["attempt_id"], row["rollout_id"]) for row in native_fates}
        legacy = ()
        if archive_rows.keys() - native_keys:
            observations = _legacy_rows(view, filters or [], attempt_id)
            legacy = _legacy_join(observations, dispositions)
            notes.append("Legacy group fates are inferred from attributable dispositions and complete archive rewards.")
        recorded = []
        for row in native_fates:
            identity = row["attempt_id"], row["rollout_id"]
            archive = archive_rows.get(identity, {})
            recorded.append(RolloutFate.model_validate(archive | row))
        configs = {key: attempt.config or {} for key, attempt in read_attempts(view.root, view=view).items()}
        fates = tuple(
            _with_archive_timing(
                fate, archive_rows.get((fate.attempt_id, fate.rollout_id), {}), configs.get(fate.attempt_id, {})
            )
            for fate in (*recorded, *(row for row in legacy if (row.attempt_id, row.rollout_id) not in native_keys))
        )
        updates = [UpdateHealth.model_validate(row) for row in view.iter_rows(UPDATE_TABLE, where=filters)]
        traces = TRACE_TABLE in view.table_names()
        provenance.append("FineStore")
    if snapshot.get("rollouts"):
        native = {(row.attempt_id, row.rollout_id): row for row in fates}
        cached = [RolloutFate.model_validate(row) for row in snapshot["rollouts"]]
        fates = (*native.values(), *(row for row in cached if (row.attempt_id, row.rollout_id) not in native))
        provenance.append("Cached FineStore and Finelog")
    if snapshot.get("lag_events") and not lag:
        lag = snapshot["lag_events"]
    wandb = _wandb_metrics(snapshot)
    if wandb:
        provenance.append("Weights & Biases")
    health, metrics = _updates(
        [*points, *snapshot.get("metrics", ()), *finelog, *wandb],
        updates,
        continuation=bool(snapshot.get("verified_continuation")),
    )
    return Dataset(
        fates,
        health,
        metrics,
        lag,
        view.token.commit_id if view and view.token else snapshot.get("commit_id"),
        traces,
        view,
        provenance,
        snapshot.get("captured_at"),
        notes,
        window=tuple(snapshot["window"]) if snapshot.get("window") else None,
        boundaries=tuple(snapshot.get("boundaries", ())),
        waits=tuple(snapshot.get("waits", ())),
        live_attempt=snapshot.get("live_attempt"),
        recipe_tis_cap=snapshot.get("recipe_tis_cap"),
    )


def _drill_row(row: RolloutFate) -> dict:
    return row.model_dump(
        include={
            "attempt_id",
            "rollout_id",
            "task_id",
            "group_id",
            "source",
            "family",
            "stop_reason",
            "reward_raw",
            "response_tokens",
            "elapsed_seconds",
            "lag",
            "log_ratio_abs_max",
            "first_nonfinite_token",
            "archive_run",
            "archive_commit_id",
        }
    ) | {"step": row.step}


def _rounded(value):
    if isinstance(value, float) and isfinite(value):
        return float(format(value, ".5g"))
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


def _compact_json(value: dict) -> str:
    return json.dumps(_rounded(literal_numbers(value)), separators=(",", ":"), allow_nan=False)


def _revision_response(
    request: Request, dataset: Dataset, payload: Callable[[], str], *, pinned: bool = False
) -> Response:
    version = repr((dataset.revision, request.url.path, request.url.query)).encode()
    tag = '"' + blake2b(version, digest_size=16).hexdigest() + '"'
    headers = {"ETag": tag, "Cache-Control": "private, max-age=31536000, immutable" if pinned else "private, no-cache"}
    known_tags = {value.strip().removeprefix("W/") for value in request.headers.get("if-none-match", "").split(",")}
    if tag in known_tags or "*" in known_tags:
        return Response(status_code=304, headers=headers)
    return Response(payload(), headers=headers, media_type="application/json")


class SummaryQuery(Selection):
    revision: str | None = None


class SliceQuery(SummaryQuery):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=15, ge=1, le=100)


class StopsQuery(SummaryQuery):
    stop_offset: int = Field(default=0, ge=0)
    bar_count: int = Field(default=40, ge=1, le=80)


class DrillQuery(Selection):
    revision: str | None = None
    group_value_filter: str | None = None
    unrecorded: bool = False
    loss_stage: Stage | None = None
    loss_reasons: str | None = Field(default=None, max_length=512)
    missing_record: bool | None = None
    stop: str | None = None
    stop_category: StopGroup | None = None
    timeout: Timeout | None = None
    timeout_limit: float | None = None
    missing_source: bool = False
    missing_stop: bool = False
    missing_timeout: bool = False
    missing_limit: bool = False
    step: int | None = None
    drill_first: int | None = None
    drill_last: int | None = None
    scatter: bool = False
    consumed: bool = False
    pivot: Literal["source"] | None = None
    selected_task: str | None = None
    selected_group: str | None = None
    selected_attempt: str | None = None
    selected_family: str | None = None
    missing_family: bool = False
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=40, ge=1, le=250)

    @field_validator("group_value_filter")
    @classmethod
    def canonical_source_group(cls, value: str | None, info: ValidationInfo) -> str | None:
        return canonical_source(value) if value is not None and info.data.get("group_by") == "source" else value

    def matches(self, row: RolloutFate, reason: str | None = None) -> bool:
        step = row.consume_step if self.consumed else row.step
        return (
            (self.step is None or self.step == step)
            and (self.drill_first is None or (step is not None and step >= self.drill_first))
            and (self.drill_last is None or (step is not None and step <= self.drill_last))
            and (self.stop is None or self.stop == row.stop_reason)
            and (self.stop_category is None or self.stop_category == stop_group(row.stop_reason))
            and (self.timeout is None or self.timeout == row.timeout_kind)
            and (self.timeout_limit is None or self.timeout_limit == row.timeout_limit_seconds)
            and (not self.missing_stop or row.stop_reason is None)
            and (not self.missing_timeout or row.timeout_kind is None)
            and (not self.missing_limit or row.timeout_limit_seconds is None)
            and (not self.missing_source or row.source is None)
            and (not self.missing_family or row.family is None)
            and (self.selected_task is None or self.selected_task == row.task_id)
            and (self.selected_group is None or self.selected_group == row.group_id)
            and (self.selected_attempt is None or self.selected_attempt == row.attempt_id)
            and (self.selected_family is None or self.selected_family == row.family)
            and (not self.scatter or (row.lag is not None and row.log_ratio_abs_max is not None))
            and (
                (self.group_value_filter is None and not self.unrecorded)
                or self.group_value_filter == (reason if self.group_by == "reason" else group_value(row, self.group_by))
            )
        )


class Snapshot(BaseModel):
    run_ids: list[str]
    cached_only: bool = False
    commit_id: str | None = None
    captured_at: str | None = None
    verified_continuation: bool = False
    window: tuple[int, int] | None = None
    boundaries: tuple[int, ...] = ()
    waits: tuple[dict, ...] = ()
    attempts: list[dict] = Field(default_factory=list)
    lag_events: list[dict] = Field(default_factory=list)
    metrics: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    rollouts: tuple[RolloutFate, ...] = ()
    live_attempt: str | None = None
    recipe_tis_cap: float | None = Field(default=None, gt=0)


def _run_attempt(view: ReadView, execution: Execution | None) -> str | None:
    if execution is None:
        return None
    attempts = read_attempts(view.root, view=view)
    if matched := [key for key, attempt in attempts.items() if attempt.iris_job_id == execution.job]:
        return matched[0] if len(matched) == 1 else None
    archive_ids = {row["attempt_id"] for row in view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, columns=("attempt_id",))}
    return next(iter(archive_ids)) if len(archive_ids) == 1 else None


@dataclass
class CheckedDataset:
    dataset: Dataset
    version: tuple
    bounds: tuple[int, int] | None
    scope: str | None
    ended: bool
    checked: float
    capture: int | None


def analysis_router(
    resolve_archive: Callable[[RunLookup], ReadView | None],
    lookup: Callable[..., RunLookup],
    finelog_reader: Callable,
    *,
    attempt_id: str | None = None,
    snapshot_path: Path | None = None,
) -> APIRouter:
    """Share Hublot's archive resolution and pin each inspector to its summary revision."""
    router = APIRouter(prefix="/analysis")
    if snapshot_path is None and (configured := os.environ.get("HUBLOT_ANALYSIS_SNAPSHOT")):
        snapshot_path = Path(configured)

    revisions: OrderedDict[str, tuple[RunLookup, Dataset]] = OrderedDict()
    lock = Lock()
    cold_load = Lock()
    latest: OrderedDict[RunLookup, CheckedDataset] = OrderedDict()

    @lru_cache(maxsize=1)
    def load_snapshot(_generation: int) -> Snapshot | None:
        return Snapshot.model_validate_json(snapshot_path.read_bytes()) if snapshot_path is not None else None

    def read_events(sql: str, limit: int) -> list[dict]:
        with finelog_reader() as read:
            return read(sql, limit)

    def load_dataset(key: RunLookup, capture: int | None, previous: CheckedDataset | None) -> CheckedDataset:
        payload = load_snapshot(capture or 0)
        snapshot = {}
        if payload is not None and key.run in payload.run_ids and key.commit_id in (None, payload.commit_id):
            snapshot = dict(payload)
        elif payload is not None and payload.cached_only and key.run in payload.run_ids:
            raise HTTPException(404, "This snapshot contains a different archive commit.")
        view = None if snapshot.get("cached_only") else resolve_archive(key)
        execution = Execution.from_link_id(key.run)
        commit = view.token.commit_id if view is not None and view.token else snapshot.get("commit_id")
        same_archive = previous is not None and commit == previous.dataset.commit_id
        scope = (
            previous.scope
            if same_archive
            else attempt_id or (_run_attempt(view, execution) if view is not None else None)
        )
        if view is not None and scope is None:
            raise HTTPException(409, "The selected execution does not identify one archive attempt.")
        bounds = snapshot.get("window")
        ended = False
        if view is not None:
            if same_archive:
                bounds = previous.bounds
                ended = previous.ended
            else:
                attempt = read_attempts(view.root, view=view).get(scope)
                ended = attempt is not None and attempt.result is not None and attempt.result.state.is_terminal
                if bounds is None:
                    stamp = [
                        row["finished_at_ms"]
                        for row in view.iter_rows(
                            ROLLOUT_ATTEMPTS_TABLE,
                            columns=("finished_at_ms",),
                            where=[("attempt_id", "==", scope), ("phase", "==", "train")],
                        )
                        if row["finished_at_ms"] is not None
                    ]
                    if stamp:
                        bounds = (min(stamp) - 3_600_000, max(stamp) + 3_600_000)
        version = (commit, _event_watermark(read_events, execution, bounds) if view is not None else (), capture)
        if previous is not None and previous.version == version:
            previous.checked = monotonic()
            return previous
        events, limited = _event_data(read_events, execution, bounds) if view is not None else ([], False)
        data = _load_dataset(view, events, snapshot, scope)
        revision = blake2b(repr((_RESPONSE_FORMAT, key.run, key.date, version)).encode(), digest_size=16)
        for event in events:
            revision.update(repr((event.get("name"), event.get("timestamp_ms"), event.get("seq"))).encode())
        data.revision = revision.hexdigest()
        if limited:
            data.notes.append("Finelog reached its read limit. Fate and lag observations may be partial.")
        return CheckedDataset(data, version, bounds, scope, ended, monotonic(), capture)

    def get_data(key: RunLookup, revision: str | None = None) -> Dataset:
        if revision:
            with lock:
                cached = revisions.get(revision)
                if cached is not None:
                    original, data = cached
                    if (key.run, key.date) == (original.run, original.date) and key.commit_id in (None, data.commit_id):
                        return data
            raise HTTPException(409, "This Analysis snapshot expired. Check latest to refresh the selection.")
        capture = snapshot_path.stat().st_mtime_ns if snapshot_path is not None else None
        with cold_load:
            checked = latest.get(key)
            if (
                checked is None
                or checked.capture != capture
                or (capture is None and not checked.ended and monotonic() - checked.checked >= _REFRESH_SECONDS)
            ):
                checked = load_dataset(key, capture, checked)
                latest[key] = checked
            latest.move_to_end(key)
            if len(latest) > 4:
                latest.popitem(last=False)
            data = checked.dataset
        with lock:
            revisions[data.revision] = (key, data)
            revisions.move_to_end(data.revision)
            if len(revisions) > 6:
                revisions.popitem(last=False)
        return data

    @router.get("")
    def summary(
        request: Request, key: Annotated[RunLookup, Depends(lookup)], query: Annotated[SummaryQuery, Query()]
    ) -> Response:
        data = get_data(key, query.revision)
        selection = Selection.model_validate(query.model_dump())
        return _revision_response(request, data, lambda: data.summaries(selection), pinned=query.revision is not None)

    @router.get("/trainer")
    def trainer(request: Request, key: Annotated[RunLookup, Depends(lookup)], revision: str | None = None) -> Response:
        data = get_data(key, revision)
        return _revision_response(request, data, lambda: data.trainer_report, pinned=revision is not None)

    @router.get("/stops")
    def stops(
        request: Request, key: Annotated[RunLookup, Depends(lookup)], query: Annotated[StopsQuery, Query()]
    ) -> Response:
        data = get_data(key, query.revision)
        selection = Selection.model_validate(query.model_dump())

        def payload() -> str:
            rows, matrix, counts, limits = data.stops_for(selection)
            available = data.dimensions["available_steps"] or [0, 0]
            if selection.start_ms is not None or selection.end_ms is not None:
                available = [min(counts, default=available[0]), max(counts, default=available[1])]
            bounds = (
                selection.first if selection.first is not None else available[0],
                selection.last if selection.last is not None else available[1],
            )
            size, bins = bins_by_step(counts, bounds, query.bar_count)
            return _compact_json(
                {
                    "total": len(rows),
                    "rows": rows[query.stop_offset : query.stop_offset + 15],
                    "bin_size": size,
                    "step_bounds": bounds,
                    "matrix": matrix | {"steps": stop_chart(bins)},
                    "limits": sorted(limits, key=lambda key: (key[0] or "", key[1], key[2])),
                    "has_elapsed": any(row["elapsed"]["count"] for row in rows),
                    "has_attempt_elapsed": any(row["attempt_elapsed"]["count"] for row in rows),
                    "has_loops": any(row["loops"] is not None for row in rows),
                }
            )

        return _revision_response(request, data, payload, pinned=query.revision is not None)

    @router.get("/slices")
    def slices(
        request: Request, key: Annotated[RunLookup, Depends(lookup)], query: Annotated[SliceQuery, Query()]
    ) -> Response:
        data = get_data(key, query.revision)
        selection = Selection.model_validate(query.model_dump())
        return _revision_response(
            request,
            data,
            lambda: _compact_json(data.slices_for(selection, query.offset, query.limit)),
            pinned=query.revision is not None,
        )

    @router.get("/rollouts")
    def matches(
        request: Request, key: Annotated[RunLookup, Depends(lookup)], query: Annotated[DrillQuery, Query()]
    ) -> Response:
        data = get_data(key, query.revision)

        def payload() -> str:
            selection = query.model_copy(update={"revision": None, "offset": 0, "limit": 40})
            rows, sources, families = data.matched_rollouts(selection)
            page = rows[query.offset : query.offset + query.limit]
            return _compact_json(
                {
                    "total": len(rows),
                    "rows": [
                        _drill_row(row) | dict(zip(("stage", "loss_evidence"), data.classify(row), strict=True))
                        for row in page
                    ],
                    "commit_id": data.commit_id,
                    "revision": data.revision,
                    "sources": sources,
                    "families": families,
                }
            )

        return _revision_response(request, data, payload, pinned=query.revision is not None)

    @router.get("/trace")
    def trace(
        request: Request,
        key: Annotated[RunLookup, Depends(lookup)],
        rollout: Annotated[str, Query(min_length=1, max_length=1024)],
        attempt: Annotated[str, Query(min_length=1, max_length=1024)],
        revision: str | None = None,
        offset: Annotated[int | None, Query(ge=0)] = None,
        limit: Annotated[int, Query(ge=1, le=250)] = 120,
    ) -> Response:
        data = get_data(key, revision)

        def payload() -> str:
            return json.dumps(read_trace(), separators=(",", ":"), allow_nan=False)

        def read_trace() -> dict:
            selected = data.rollout_index.get((attempt, rollout))
            if selected is None:
                raise HTTPException(404, "Unknown rollout in the selected run.")
            result = {"producer": PRODUCER, "rollout": literal_numbers(selected.model_dump(by_alias=True)), "tokens": []}
            if not data.trace_available or data.view is None:
                return result | {"status": "not_recorded"}
            row = data.view.point(TRACE_TABLE, attempt_id=attempt, rollout_id=rollout)
            if row is None:
                return result | {"status": "not_flagged"}
            stored = TokenTraceRow.model_validate(row)
            start = offset if offset is not None else max(0, (selected.first_nonfinite_token or 0) - 8)
            unit_ppo_ratio = any(
                point["attempt_id"] == attempt
                and point["step"] == selected.consume_step
                and _unit_ppo_ratio(point["values"])
                for point in data.metrics
            )
            tokens = token_page(stored, selected, start, limit + 1, unit_ppo_ratio=unit_ppo_ratio)
            return literal_numbers(
                result
                | {
                    "status": "available" if tokens else "out_of_range",
                    "flags": stored.flags,
                    "tokens": [token.model_dump() for token in tokens[:limit]],
                    "offset": start,
                    "next": tokens[limit].token_index if len(tokens) > limit else None,
                }
            )

        return _revision_response(request, data, payload, pinned=revision is not None)

    return router
